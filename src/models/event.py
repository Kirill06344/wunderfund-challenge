"""Событийная память (H05): MLP на каждой строке и LSTM, которая обновляется только на сменах цен i0.

У строковых RNN состояние меняется каждый шаг: в долгом затишье память о последних событиях размывается,
а градиент TBPTT короче отрезка. Скоримые строки в 10+ шагах после смены цен — 46% скоримых при GWP 0.56.
Здесь у истории другое время. Событие — смена любой из 22 ценовых колонок i0 к текущей строке (только вход,
причинно, без таргетов). На событии LSTM получает строку и сводку закончившегося отрезка: изменение колонок
от прошлого события, Σ|Δx| и длину; между событиями её состояние не меняется. MLP на каждой строке видит
сырые признаки и EMA-отклонения (как Md), поток Δx, сводку текущего отрезка и состояние событий.

Отрезок держат три состояния: `xev` — строка последнего события, `segabs` — Σ|Δx| после него, `age` — строк
после него. В начале посл. всё нули, поэтому первая строка с ненулевыми ценами — событие.

Обучение (T > 1): отрезки — векторно (cummax/cumsum), события чанка упаковываются по посл. и идут одним
cuDNN-вызовом; состояние строки — после последнего события не позже неё. Шаг (T = 1, экспорт и C): тот же LSTM
на одной строке, новое состояние берётся только на событии (`where`). Обе ветки обязаны совпадать (тесты).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .base import N_FEATURES, N_TARGETS, DistHead, StackBase

PRICE_COLUMNS = 22                    # i0: 11 бид + 11 аск, порядок utils.FEATURE_COLUMNS
SEGMENT_WIDTH = 3 * N_FEATURES + 1    # Δx, x − x_события, log(Σ|Δx| + 1), log(возраст + 1)


class EventStack(StackBase):
    def __init__(self, hidden: int = 256, layers: int = 2, ema_scales: tuple = (), vol_scales: tuple = (),
                 dist_bins: int = 0, event_hidden: int = 64, event_in: int = 32):
        super().__init__(ema_scales=ema_scales, vol_scales=vol_scales)
        if event_hidden < 1 or event_in < 1:
            raise ValueError('event: --event-hidden и --event-in больше нуля')
        self.event_hidden = event_hidden
        width = self.input_width + SEGMENT_WIDTH
        widths = [width + event_hidden] + [max(8, hidden // 4 ** i) for i in range(layers)]
        body = []
        for a, b in zip(widths, widths[1:]):
            body += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*body)
        self.reg_head = DistHead(widths[-1], dist_bins) if dist_bins else nn.Linear(widths[-1], N_TARGETS)
        self.event_proj = nn.Linear(N_FEATURES + SEGMENT_WIDTH, event_in)
        self.event_rnn = nn.LSTM(event_in, event_hidden, batch_first=True)
        # Нормировка по статистикам train (`set_input_stats`): вход MLP и вход LSTM — сырые колонки и сводка отрезка.
        self.register_buffer('in_shift', torch.zeros(width))
        self.register_buffer('in_scale', torch.ones(width))
        self.register_buffer('ev_shift', torch.zeros(N_FEATURES + SEGMENT_WIDTH))
        self.register_buffer('ev_scale', torch.ones(N_FEATURES + SEGMENT_WIDTH))

    def set_input_stats(self, shift, scale) -> None:
        shift, scale = torch.as_tensor(shift), torch.as_tensor(scale)
        pick = torch.cat([torch.arange(N_FEATURES), torch.arange(self.input_width, len(shift))])
        with torch.no_grad():
            self.in_shift.copy_(shift)
            self.in_scale.copy_(scale)
            self.ev_shift.copy_(shift[pick])
            self.ev_scale.copy_(scale[pick])

    @property
    def n_net_states(self) -> int:
        return 0

    @property
    def first_linear(self):
        raise NotImplementedError('event: нормировка своя')

    def state_names(self) -> tuple:
        return (*self.ema_state_names(), 'prev', 'xev', 'segabs', 'age', 'event_h', 'event_c')

    def zero_state(self, batch: int, device) -> tuple:
        rows = [torch.zeros(batch, 1, w, device=device) for w in (N_FEATURES, N_FEATURES, N_FEATURES, 1)]
        cell = [torch.zeros(1, batch, self.event_hidden, device=device) for _ in range(2)]
        return (*self.ema_zero_state(batch, device), *rows, *cell)

    @staticmethod
    def segments(x, prev, xev, segabs, age):
        """Отрезки между событиями по строкам чанка, причинно, с состоянием конца прошлого чанка.

        → (Δx, событие (B, T, 1), x последнего события, Σ|Δx| после него, возраст; те же x_события, Σ|Δx| и
        возраст на предыдущей строке — сводка отрезка, который закрывает событие)."""
        shifted = torch.cat([prev, x[:, :-1]], 1) if x.shape[1] > 1 else prev
        dx = x - shifted
        event = dx[..., :PRICE_COLUMNS].abs().amax(-1, keepdim=True) > 0
        if x.shape[1] == 1:
            return (dx, event, torch.where(event, x, xev),
                    torch.where(event, torch.zeros_like(segabs), segabs + dx.abs()),
                    torch.where(event, torch.zeros_like(age), age + 1), xev, segabs, age)
        at = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
        last = torch.where(event, at, torch.full_like(at, -1)).cummax(1).values    # последнее событие ≤ t
        seen, index = last >= 0, last.clamp_min(0)
        xev_t = torch.where(seen, x.gather(1, index.expand(-1, -1, x.shape[-1])), xev)
        # Σ|Δx| в float64: разность накопленных сумм, а шаг копит по строке — расхождение ниже 1e-6.
        total = dx.abs().double().cumsum(1)
        since = total - total.gather(1, index.expand(-1, -1, total.shape[-1]))
        segabs_t = torch.where(seen, since, segabs.double() + total).to(x.dtype)
        age_t = torch.where(seen, (at - last).to(x.dtype), age + (at + 1).to(x.dtype))
        before = lambda now, carry: torch.cat([carry, now[:, :-1]], 1)
        return dx, event, xev_t, segabs_t, age_t, before(xev_t, xev), before(segabs_t, segabs), before(age_t, age)

    def stat_input(self, features):
        """Вход MLP до нормировки по целой посл. с нулевого состояния — для статистик train."""
        states = self.zero_state(features.shape[0], features.device)
        lead = len(self.ema_state_names())
        aug = self.augment(features, states[0])[0] if lead else features
        dx, _, xev_t, segabs_t, age_t, *_ = self.segments(features, *states[lead:lead + 4])
        return torch.cat([aug, dx, features - xev_t, torch.log(segabs_t + 1), torch.log(age_t + 1)], -1)

    def event_memory(self, z, event, h0, c0):
        """Состояние LSTM по строкам (B, T, H) и на конец чанка: обновление только на событиях."""
        if z.shape[1] == 1:
            _, (h1, c1) = self.event_rnn(self.event_proj(z), (h0, c0))
            gate = event.transpose(0, 1)                       # (1, B, 1)
            h, c = torch.where(gate, h1, h0), torch.where(gate, c1, c0)
            return h.transpose(0, 1), h, c
        flat = event[..., 0]
        counts = flat.sum(1)
        rows = h0[0].unsqueeze(1).expand(-1, z.shape[1], -1)  # до первого события чанка — состояние с прошлого
        if not bool(counts.any()):
            return rows, h0, c0
        b, t = flat.nonzero(as_tuple=True)                     # по посл., внутри — по времени
        k = torch.arange(len(b), device=z.device) - (counts.cumsum(0) - counts)[b]
        has = (counts > 0).nonzero(as_tuple=True)[0]
        slot = torch.cumsum(counts > 0, 0) - 1
        padded = z.new_zeros(len(has), int(counts.max()), self.event_proj.out_features).index_put(
            (slot[b], k), self.event_proj(z[b, t]))
        packed = pack_padded_sequence(padded, counts[has].cpu(), batch_first=True, enforce_sorted=False)
        out, (hn, cn) = self.event_rnn(packed, (h0[:, has], c0[:, has]))
        out = pad_packed_sequence(out, batch_first=True, total_length=padded.shape[1])[0]
        full = out.new_zeros(z.shape[0], *out.shape[1:]).index_copy(0, has, out)
        rank = flat.long().cumsum(1) - 1                       # номер последнего события ≤ t в чанке
        picked = full.gather(1, rank.clamp_min(0).unsqueeze(-1).expand(-1, -1, full.shape[-1]))
        rows = torch.where((rank >= 0).unsqueeze(-1), picked, rows)
        return rows, h0.index_copy(1, has, hn), c0.index_copy(1, has, cn)

    def forward(self, features, *states):
        lead = len(self.ema_state_names())
        prev, xev, segabs, age, h0, c0 = states[lead:lead + 6]
        if lead:
            aug, ema_out = self.augment(features, states[0])
            trailing = (ema_out,)
        else:
            aug, trailing = features, ()
        dx, event, xev_t, segabs_t, age_t, xev_b, segabs_b, age_b = self.segments(features, prev, xev, segabs, age)
        shifted = torch.cat([prev, features[:, :-1]], 1) if features.shape[1] > 1 else prev
        closing = torch.cat([features, dx, shifted - xev_b, torch.log(segabs_b + 1), torch.log(age_b + 1)], -1)
        rows, h, c = self.event_memory((closing - self.ev_shift) * self.ev_scale, event, h0, c0)
        wide = torch.cat([aug, dx, features - xev_t, torch.log(segabs_t + 1), torch.log(age_t + 1)], -1)
        prediction = self.reg_head(self.body(torch.cat([(wide - self.in_shift) * self.in_scale, rows], -1)))
        return (prediction, *trailing, features[:, -1:], xev_t[:, -1:], segabs_t[:, -1:], age_t[:, -1:], h, c)
