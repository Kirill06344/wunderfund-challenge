"""Онлайн-адаптация на valid: верхняя граница с настоящими метками.

Модель, обученная на train, идёт по последовательностям valid по порядку,
группами по `--group`. Группа сначала предсказывается текущими весами
(это и скорится), потом модель делает `--passes` проходов TBPTT по этой же
группе с её метками — как в обучении, шаг оптимизатора на каждый чанк.
Следующая группа предсказывается уже подстроенной моделью. Так на тесте
было бы, если бы метки прошедшей последовательности становились известны
к началу следующей; настоящих меток там нет, поэтому это потолок: если он
мал, схему с разметчиком (двунаправленная сеть по завершённой посл.)
не строим.

Каждое значение `--lrs` — отдельная копия модели со своим Adam, `0` —
замороженная модель, контроль. Данные читаются один раз на группу.

    python -m training.online --data /kaggle/input/wnn-valid-full \
        --mask /kaggle/input/wnn-valid-mask --base /kaggle/input/wnn-online-base \
        --out /kaggle/working/model --lrs 0,3e-5,1e-4,3e-4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from training.codehash import package_hash
from training.models import N_TARGETS, build
from training.data import METRIC_CLIP, WARMUP, resolve_file
from training.losses import global_weighted_pearson, weighted_mse
from training.loops import set_seeds


def load_base(folder: Path, device):
    log = json.loads(resolve_file(folder, 'training_log.json').read_text())
    args = log['args']
    model = build(args['arch'], hidden=args['hidden'], layers=args['layers'],
                  standardize=args.get('standardize', False),
                  head_hidden=args.get('head_hidden', 0), dropout=args.get('dropout', 0.0))
    state = torch.load(resolve_file(folder, 'model_last.pt'), map_location='cpu')
    model.load_state_dict(state)
    return model.to(device), args


def predict(model, x, chunk: int, device):
    model.eval()
    out = []
    with torch.no_grad():
        hiddens = model.zero_state(x.shape[0], device)
        for at in range(0, x.shape[1], chunk):
            prediction, *hiddens = model(x[:, at:at + chunk], *hiddens)
            out.append(prediction)
    return torch.cat(out, 1)[:, WARMUP:].float().cpu().numpy()


def adapt(model, optimizer, x, y, chunk: int, device):
    model.train()
    hiddens = model.zero_state(x.shape[0], device)
    total = 0.0
    for at in range(0, x.shape[1], chunk):
        label = torch.clamp(y[:, at:at + chunk], -METRIC_CLIP, METRIC_CLIP)
        weight = label.abs()
        if at < WARMUP:
            weight[:, :WARMUP - at] = 0.0
        prediction, *hiddens = model(x[:, at:at + chunk], *hiddens)
        loss = weighted_mse(prediction, label, weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        hiddens = [h.detach() for h in hiddens]
        total += float(loss.detach())
    return total


def finetune(args, features, y_all, scored, lrs, device, out, code_hash, steps):
    """Потолок адаптации к периоду: полное дообучение на чётных, оценка на нечётных."""
    count = len(y_all)
    fit, test = np.arange(0, count, 2), np.arange(1, count, 2)
    rng = np.random.default_rng(args.seed)
    rows = []
    y_req = y_all[test, WARMUP:]
    s_test = scored[test]
    report = {'args': vars(args), 'code_hash': code_hash, 'configs': []}
    for lr in lrs:
        model, base_args = load_base(Path(args.base), device)
        history = []
        if lr > 0:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            total = args.finetune_epochs * int(np.ceil(len(fit) / args.batch)) * int(
                np.ceil(steps / args.chunk))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total)
            for epoch in range(args.finetune_epochs):
                order = rng.permutation(fit)
                running = 0.0
                for b in range(0, len(order), args.batch):
                    index = np.sort(order[b:b + args.batch])
                    x = torch.from_numpy(np.asarray(features[index, :steps], dtype=np.float32)).to(device)
                    y = torch.from_numpy(y_all[index]).to(device)
                    model.train()
                    hiddens = model.zero_state(len(index), device)
                    for at in range(0, steps, args.chunk):
                        label = torch.clamp(y[:, at:at + args.chunk], -METRIC_CLIP, METRIC_CLIP)
                        weight = label.abs()
                        if at < WARMUP:
                            weight[:, :WARMUP - at] = 0.0
                        prediction, *hiddens = model(x[:, at:at + args.chunk], *hiddens)
                        loss = weighted_mse(prediction, label, weight)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        hiddens = [h.detach() for h in hiddens]
                        running += float(loss.detach())
                history.append(running)
                print(f'lr {lr:g} эпоха {epoch + 1}: loss {running:.2f}', flush=True)
        p = np.empty((len(test), steps - WARMUP, N_TARGETS), dtype=np.float32)
        for b in range(0, len(test), args.batch):
            index = test[b:b + args.batch]
            x = torch.from_numpy(np.asarray(features[index, :steps], dtype=np.float32)).to(device)
            p[b:b + len(index)] = predict(model, x, args.chunk, device)
        total_s, sides = global_weighted_pearson(y_req[s_test], p[s_test])
        outside, _ = global_weighted_pearson(y_req[~s_test], p[~s_test])
        report['configs'].append({'lr': lr, 'scored': total_s, 'sides': sides,
                                  'unscored': outside, 'loss': history})
        rows.append(f'| {lr:g} | {total_s:.5f} | {outside:.5f} |')
        print(rows[-1], flush=True)
    (out / 'finetune_report.json').write_text(json.dumps(report, indent=2))
    print('| lr | нечёт скор. | нечёт вне маски |\n|---|---:|---:|\n' + '\n'.join(rows), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='features.npy/targets.npy valid')
    parser.add_argument('--mask', required=True, help='mask.npy (is_scored), тот же порядок')
    parser.add_argument('--base', required=True, help='model_last.pt + training_log.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--lrs', default='0,3e-5,1e-4,3e-4')
    parser.add_argument('--group', type=int, default=8, help='посл. между обновлениями')
    parser.add_argument('--passes', type=int, default=1)
    parser.add_argument('--beta1', type=float, default=0.8)
    parser.add_argument('--beta2', type=float, default=0.95)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--blocks', type=int, default=8, help='отчёт по блокам посл.')
    parser.add_argument('--sequences', type=int, default=0, help='смоук: только первые N')
    parser.add_argument('--steps-per-sequence', type=int, default=0, help='смоук')
    parser.add_argument('--finetune-epochs', type=int, default=0,
                        help='вместо онлайна: дообучить на чётных посл. столько эпох '
                             '(батч --batch, lr по косинусу к нулю), скорить нечётные')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--expect-code-hash', default='')
    args = parser.parse_args(argv)

    code_hash = package_hash(Path(__file__).resolve().parent)
    if args.expect_code_hash and args.expect_code_hash != code_hash:
        raise SystemExit(f'хэш пакета {code_hash} != ожидаемого {args.expect_code_hash}')
    set_seeds(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type != 'cuda':
        raise SystemExit('GPU не найден')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    features = np.load(resolve_file(Path(args.data), 'features.npy'), mmap_mode='r')
    targets = np.load(resolve_file(Path(args.data), 'targets.npy'), mmap_mode='r')
    mask = np.load(resolve_file(Path(args.mask), 'mask.npy'), mmap_mode='r')
    count = args.sequences or len(features)
    steps = args.steps_per_sequence or features.shape[1]
    y_all = np.array(targets[:count, :steps], dtype=np.float32)
    scored = np.asarray(mask[:count, WARMUP:steps], dtype=bool)

    lrs = [float(v) for v in args.lrs.split(',')]
    if args.finetune_epochs:
        return finetune(args, features, y_all, scored, lrs, device, out, code_hash, steps)
    models, optimizers = [], []
    for lr in lrs:
        model, base_args = load_base(Path(args.base), device)
        models.append(model)
        optimizers.append(None if lr == 0 else torch.optim.Adam(
            model.parameters(), lr=lr, betas=(args.beta1, args.beta2)))
    print(f'устройство {device}, посл. {count} x {steps}, группа {args.group}, '
          f'проходов {args.passes}, lr {lrs}, база {base_args["arch"]}-{base_args["hidden"]}',
          flush=True)

    preds = [np.empty((count, steps - WARMUP, N_TARGETS), dtype=np.float32) for _ in lrs]
    losses = [[] for _ in lrs]
    started = time.perf_counter()
    for start in range(0, count, args.group):
        stop = min(start + args.group, count)
        x = torch.from_numpy(np.asarray(features[start:stop, :steps], dtype=np.float32)).to(device)
        y = torch.from_numpy(y_all[start:stop]).to(device)
        for k, (model, optimizer) in enumerate(zip(models, optimizers)):
            preds[k][start:stop] = predict(model, x, args.chunk, device)
            if optimizer is not None:
                for _ in range(args.passes):
                    losses[k].append(adapt(model, optimizer, x, y, args.chunk, device))
        if (start // args.group) % 25 == 0:
            print(f'{stop}/{count} посл., {time.perf_counter() - started:.0f} с', flush=True)

    y_req = y_all[:, WARMUP:]
    edges = np.linspace(0, count, args.blocks + 1).astype(int)
    report = {'args': vars(args), 'code_hash': code_hash, 'device': str(device),
              'base_args': base_args, 'configs': []}
    header = '| lr | скор. все | вне маски | ' + ' | '.join(
        f'блок {i + 1}' for i in range(args.blocks)) + ' |'
    lines = [header, '|---|' + '---:|' * (args.blocks + 2)]
    for lr, p, loss in zip(lrs, preds, losses):
        total, sides = global_weighted_pearson(y_req[scored], p[scored])
        outside, _ = global_weighted_pearson(y_req[~scored], p[~scored])
        per_block = [global_weighted_pearson(y_req[a:b][scored[a:b]], p[a:b][scored[a:b]])[0]
                     for a, b in zip(edges, edges[1:])]
        report['configs'].append({'lr': lr, 'scored': total, 'sides': sides,
                                  'unscored': outside, 'blocks': per_block,
                                  'loss_first': loss[:5], 'loss_last': loss[-5:]})
        lines.append(f'| {lr:g} | {total:.5f} | {outside:.5f} | '
                     + ' | '.join(f'{v:.4f}' for v in per_block) + ' |')
        np.save(out / f'pred_scored_lr{lr:g}.npy', p[scored].astype(np.float16))
    report['elapsed_s'] = time.perf_counter() - started
    (out / 'online_report.json').write_text(json.dumps(report, indent=2))
    print('\n'.join(lines), flush=True)
    print(f'готово за {report["elapsed_s"] / 60:.1f} мин', flush=True)


if __name__ == '__main__':
    main()
