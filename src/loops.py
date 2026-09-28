"""Циклы вне основной эпохи: случайные окна, оценка отложки, сиды."""
from __future__ import annotations

import random

import numpy as np
import torch

from src.data import METRIC_CLIP, WARMUP
from src.losses import global_weighted_pearson, weighted_mse
from src.models import N_TARGETS



def noise_rng_needed(args) -> bool:
    return args.input_noise > 0 or getattr(args, 'level_shift', 0) > 0


def train_windows(model, optimizer, scheduler, train_x, train_y, seq_weight, rng,
                  steps: int, args, device):
    """Эпоха на случайных окнах: батч — `--batch` окон длины `--window`.

    Каждое окно — случайная посл. и случайное начало; состояние в начале окна
    нулевое, первые `--burn-in` шагов его разгоняют и в лосс не идут (у окна
    с начала посл. — как на инференсе, только warm-up 99). Соседние шаги
    оптимизатора видят разные посл., а не 40 кусков одних и тех же 32.
    """
    length, total = args.window, train_x.shape[1]
    running, seen = 0.0, 0
    for _ in range(steps):
        index = rng.integers(0, len(train_x), args.batch)
        starts = rng.integers(0, total - length + 1, args.batch)
        x = torch.from_numpy(np.stack([np.asarray(train_x[i, a:a + length], dtype=np.float32)
                                       for i, a in zip(index, starts)])).to(device)
        y = torch.from_numpy(np.stack([np.asarray(train_y[i, a:a + length], dtype=np.float32)
                                       for i, a in zip(index, starts)])).to(device)
        label = torch.clamp(y, -METRIC_CLIP, METRIC_CLIP)
        weight = label.abs()
        step = torch.from_numpy(starts).to(device).view(-1, 1) + torch.arange(length, device=device)
        skip = torch.arange(length, device=device).view(1, -1) < args.burn_in
        skip = skip & (torch.from_numpy(starts).to(device).view(-1, 1) > 0)
        keep = (~skip) & (step >= WARMUP)
        weight = weight * keep.unsqueeze(-1)
        if seq_weight is not None:
            weight = weight * torch.from_numpy(
                seq_weight[index].astype(np.float32)).to(device).view(-1, 1, 1)
        hiddens = model.zero_state(args.batch, device)
        prediction, *_ = model(x, *hiddens)
        loss = weighted_mse(prediction, label, weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += float(loss.detach()) * args.batch
        seen += args.batch
    return running, seen


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, features, targets, device, chunk: int, batch: int):
    """Прогон отложенных последовательностей с переносом состояния по чанкам."""
    model.eval()
    collected_y, collected_p = [], []
    with torch.no_grad():
        for start in range(0, len(features), batch):
            x = torch.from_numpy(np.array(features[start:start + batch], dtype=np.float32))
            y = torch.from_numpy(np.array(targets[start:start + batch], dtype=np.float32))
            hiddens = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], chunk):
                piece = x[:, at:at + chunk].to(device)
                prediction, *hiddens = model(piece, *hiddens)
                keep = slice(max(0, WARMUP - at), None)
                if prediction[:, keep].numel():
                    collected_p.append(prediction[:, keep].reshape(-1, N_TARGETS).cpu().numpy())
                    collected_y.append(y[:, at:at + chunk][:, keep].reshape(-1, N_TARGETS).numpy())
    model.train()
    return global_weighted_pearson(np.concatenate(collected_y), np.concatenate(collected_p))
