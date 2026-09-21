"""Обучение GRU-128x2 под метрику Global Weighted Pearson.

Запускается и на Kaggle (GPU), и локально на CPU для смоук-теста:

    python training/train_gru.py --data data/subset_200 --out runs/gru_v1 \
        --epochs 1 --sequences 8 --steps-per-sequence 2000   # смоук, секунды
    python training/train_gru.py --data /kaggle/input/wnn-subset-200 \
        --out /kaggle/working/gru_v1 --epochs 8              # Kaggle

Архитектура повторяет baseline (два однослойных GRU-128 + линейная голова),
чтобы экспорт в ONNX имел тот же интерфейс: входы features/hidden_0/hidden_1,
выходы prediction/next_hidden_0/next_hidden_1. Тогда `solution.py` от baseline
работает без правок, а бюджет времени остаётся измеренным (32.6 мкс/строку).

Лосс — взвешенный MSE с весами `w = |clip(y, -2, 2)|`, ровно теми, которыми
метрика взвешивает корреляцию: строки с нулевым таргетом на скор не влияют.

Сиды фиксируются с первого запуска: верификация топ-8 требует воспроизводимого
кода обучения.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn as nn

WARMUP = 99
N_FEATURES = 112
N_TARGETS = 2
METRIC_CLIP = 2.0
HIDDEN = 128


class GruStack(nn.Module):
    """Два однослойных GRU со своими скрытыми состояниями + линейная голова."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.gru_0 = nn.GRU(N_FEATURES, hidden, batch_first=True)
        self.gru_1 = nn.GRU(hidden, hidden, batch_first=True)
        self.reg_head = nn.Linear(hidden, N_TARGETS)

    def forward(self, features, hidden_0, hidden_1):
        out, next_hidden_0 = self.gru_0(features, hidden_0)
        out, next_hidden_1 = self.gru_1(out, hidden_1)
        return self.reg_head(out), next_hidden_0, next_hidden_1

    def zero_state(self, batch: int, device):
        shape = (1, batch, self.gru_0.hidden_size)
        return (torch.zeros(shape, device=device), torch.zeros(shape, device=device))


def weighted_mse(prediction, target, weight):
    total = weight.sum()
    if total <= 0:
        return prediction.sum() * 0.0
    return (weight * (prediction - target) ** 2).sum() / total


def global_weighted_pearson(target, prediction):
    """Та же формула, что в utils.weighted_pearson, по всем строкам сразу."""
    target = np.clip(target, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    prediction = np.clip(prediction, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    scores = []
    for side in range(target.shape[1]):
        y, p = target[:, side], prediction[:, side]
        w = np.abs(y)
        total = w.sum()
        if total < 1e-8:
            scores.append(0.0)
            continue
        yc = y - np.sum(w * y) / total
        pc = p - np.sum(w * p) / total
        sy = np.sqrt(np.sum(w * yc * yc) / total)
        sp = np.sqrt(np.sum(w * pc * pc) / total)
        scores.append(0.0 if sy <= 1e-8 or sp <= 1e-8
                      else float(np.sum(w * yc * pc) / total / (sy * sp)))
    return float(np.mean(scores)), scores


def resolve_data(path: Path) -> Path:
    """Найти папку с features.npy.

    На Kaggle датасет монтируется не всегда по ожидаемому слагу, поэтому если
    по указанному пути файла нет — ищем его под /kaggle/input, а не падаем.
    """
    if (path / 'features.npy').exists():
        return path
    for root in (path, Path('/kaggle/input')):
        if root.exists():
            found = sorted(root.rglob('features.npy'))
            if found:
                print(f'features.npy найден в {found[0].parent}', flush=True)
                return found[0].parent
    for root in (path, Path('/kaggle/input')):
        print(f'содержимое {root}:',
              [str(p) for p in root.rglob('*')][:40] if root.exists() else 'нет такого пути',
              flush=True)
    raise SystemExit(f'не нашёл features.npy под {path}')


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
            hidden_0, hidden_1 = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], chunk):
                piece = x[:, at:at + chunk].to(device)
                prediction, hidden_0, hidden_1 = model(piece, hidden_0, hidden_1)
                keep = slice(max(0, WARMUP - at), None)
                if prediction[:, keep].numel():
                    collected_p.append(prediction[:, keep].reshape(-1, N_TARGETS).cpu().numpy())
                    collected_y.append(y[:, at:at + chunk][:, keep].reshape(-1, N_TARGETS).numpy())
    model.train()
    return global_weighted_pearson(np.concatenate(collected_y), np.concatenate(collected_p))


def export_onnx(model, path: Path, device):
    """Интерфейс один в один с baseline.onnx: батч 1, один шаг за вызов."""
    model.eval()
    dummy = (torch.zeros(1, 1, N_FEATURES, device=device),
             torch.zeros(1, 1, HIDDEN, device=device),
             torch.zeros(1, 1, HIDDEN, device=device))
    torch.onnx.export(
        model, dummy, str(path), opset_version=17,
        input_names=['features', 'hidden_0', 'hidden_1'],
        output_names=['prediction', 'next_hidden_0', 'next_hidden_1'],
        dynamo=False,
    )
    model.train()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/kaggle/input/wnn-subset-200',
                        help='папка с features.npy/targets.npy')
    parser.add_argument('--out', default='/kaggle/working/model')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=16, help='последовательностей в батче')
    parser.add_argument('--chunk', type=int, default=512, help='шагов на один backward (TBPTT)')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--holdout', type=int, default=20, help='последовательностей на отложку')
    parser.add_argument('--sequences', type=int, default=0, help='0 = все (для смоук-теста)')
    parser.add_argument('--steps-per-sequence', type=int, default=0, help='0 = все 20000')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args(argv)

    set_seeds(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = resolve_data(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    features = np.load(data / 'features.npy', mmap_mode='r')
    targets = np.load(data / 'targets.npy', mmap_mode='r')
    if args.sequences:
        features, targets = features[:args.sequences], targets[:args.sequences]
    if args.steps_per_sequence:
        features = features[:, :args.steps_per_sequence]
        targets = targets[:, :args.steps_per_sequence]
    holdout = min(args.holdout, max(1, len(features) // 5))
    train_x, train_y = features[holdout:], targets[holdout:]
    hold_x, hold_y = features[:holdout], targets[:holdout]
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    print(f'устройство: {device}, обучение {len(train_x)} послед. x {train_x.shape[1]} шагов, '
          f'отложка {len(hold_x)}', flush=True)

    model = GruStack().to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batches_per_epoch = max(1, int(np.ceil(len(train_x) / args.batch)))
    chunks_per_batch = int(np.ceil(train_x.shape[1] / args.chunk))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, pct_start=0.15,
        total_steps=max(1, args.epochs * batches_per_epoch * chunks_per_batch))
    print(f'параметров: {parameters}', flush=True)

    rng = np.random.default_rng(args.seed)
    history = []
    # Сохраняем и лучшую по отложке эпоху, и последнюю: OneCycle отжигает lr к
    # нулю, поэтому последняя обычно и есть лучшая, но отложка всего из 20
    # последовательностей шумит — выбор между ними делаем не здесь, а прогоном
    # обеих на полном valid.
    best_score, best_epoch, best_state = -float('inf'), 0, None
    started = time.perf_counter()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_x))
        running, seen = 0.0, 0
        for batch_start in range(0, len(order), args.batch):
            index = np.sort(order[batch_start:batch_start + args.batch])
            x = torch.from_numpy(np.array(train_x[index], dtype=np.float32))
            y = torch.from_numpy(np.array(train_y[index], dtype=np.float32))
            hidden_0, hidden_1 = model.zero_state(x.shape[0], device)
            for at in range(0, x.shape[1], args.chunk):
                piece = x[:, at:at + args.chunk].to(device)
                label = torch.clamp(y[:, at:at + args.chunk].to(device), -METRIC_CLIP, METRIC_CLIP)
                weight = label.abs()
                if at < WARMUP:  # warm-up не скорится — и не учим на нём
                    weight[:, :WARMUP - at] = 0.0
                prediction, hidden_0, hidden_1 = model(piece, hidden_0, hidden_1)
                loss = weighted_mse(prediction, label, weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                hidden_0, hidden_1 = hidden_0.detach(), hidden_1.detach()
                running += float(loss.detach()) * piece.shape[0]
                seen += piece.shape[0]
        score, sides = evaluate(model, hold_x, hold_y, device, args.chunk, args.batch)
        elapsed = time.perf_counter() - started
        history.append({'epoch': epoch + 1, 'train_loss': running / max(1, seen),
                        'holdout_gwp': score, 'holdout_t0': sides[0], 'holdout_t1': sides[1],
                        'minutes': round(elapsed / 60, 2)})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'эпоха {epoch + 1}/{args.epochs}: loss {running / max(1, seen):.5f}, '
              f'отложка GWP {score:.4f} (t0 {sides[0]:.4f} / t1 {sides[1]:.4f}), '
              f'{elapsed / 60:.1f} мин', flush=True)

    minutes = round((time.perf_counter() - started) / 60, 2)
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    torch.save(last_state, out / 'model_last.pt')
    export_onnx(model.cpu(), out / 'model_last.onnx', torch.device('cpu'))
    if best_state is not None and best_epoch != len(history):
        model.load_state_dict(best_state)
        torch.save(best_state, out / 'model.pt')
        export_onnx(model.cpu(), out / 'model.onnx', torch.device('cpu'))
    else:  # лучшая эпоха и есть последняя — второй файл был бы копией
        torch.save(last_state, out / 'model.pt')
        export_onnx(model.cpu(), out / 'model.onnx', torch.device('cpu'))

    (out / 'training_log.json').write_text(json.dumps({
        'args': vars(args), 'parameters': parameters, 'device': str(device),
        'train_sequences': len(train_x), 'holdout_sequences': len(hold_x),
        'torch': torch.__version__, 'history': history,
        'best_epoch': best_epoch, 'best_holdout_gwp': best_score,
        'last_holdout_gwp': history[-1]['holdout_gwp'] if history else None,
        'minutes': minutes,
    }, indent=2))
    print(f'лучшая эпоха {best_epoch} (отложка {best_score:.4f}), '
          f'последняя {len(history)} (отложка {history[-1]["holdout_gwp"]:.4f})', flush=True)
    print(f'готово: {out}/model.onnx (лучшая), {out}/model_last.onnx (последняя)', flush=True)


if __name__ == '__main__':
    main()
