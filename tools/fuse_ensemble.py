"""Склеить несколько stateful ONNX-графов в один с усреднением внутри.

Пара через `solution_ens.py` стоит 61.83 мкс/строку при 27.3 + 22.75 у
участников по отдельности: ~12 мкс уходит на второй `session.run` и Python
вокруг него (results, 24.09). Один граф — один вызов на строку, и тогда
одномодельный `submission/solution.py` подходит без правок: он берёт все
входы, кроме `features`, как состояния и ждёт выходы `next_<имя>`.

Участник `i` получает префикс `m<i>_` на всех именах, вход `features` общий,
прогнозы складываются в порядке аргументов и умножаются на 1/N — тот же
порядок и та же арифметика, что в `solution_ens.py`. С `--weights a,b,…` каждый прогноз
сначала умножается на свой вес (сумма весов — 1), и 1/N уже не нужен.

    .venv/bin/python tools/fuse_ensemble.py --out runs/x/model.onnx a.onnx b.onnx
    .venv/bin/python tools/fuse_ensemble.py --out runs/x/model.onnx --weights 0.6,0.4 a.onnx b.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def prefixed(model: onnx.ModelProto, prefix: str) -> onnx.GraphProto:
    graph = model.graph
    rename = {}
    for value in list(graph.input) + list(graph.output):
        if value.name == 'features':
            continue
        if value.name.startswith('next_'):
            rename[value.name] = f'next_{prefix}{value.name[5:]}'
        else:
            rename[value.name] = f'{prefix}{value.name}'
    for node in graph.node:
        for name in list(node.output):
            rename.setdefault(name, f'{prefix}{name}')
        node.name = f'{prefix}{node.name}'
    for init in graph.initializer:
        rename.setdefault(init.name, f'{prefix}{init.name}')

    def swap(name: str) -> str:
        return rename.get(name, name)

    for node in graph.node:
        node.input[:] = [swap(n) for n in node.input]
        node.output[:] = [swap(n) for n in node.output]
    for init in graph.initializer:
        init.name = swap(init.name)
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        value.name = swap(value.name)
    return graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--weights', default='', help='веса участников через запятую, сумма 1')
    parser.add_argument('models', nargs='+')
    args = parser.parse_args()
    weights = [float(w) for w in args.weights.split(',')] if args.weights else None
    if weights is not None and (len(weights) != len(args.models) or abs(sum(weights) - 1) > 1e-6):
        raise SystemExit(f'--weights: нужно {len(args.models)} весов с суммой 1, дано {weights}')

    nodes, inits, inputs, outputs, predictions = [], [], [], [], []
    features = None
    opsets = {}
    for i, path in enumerate(args.models):
        model = onnx.load(path)
        for opset in model.opset_import:
            opsets[opset.domain] = max(opsets.get(opset.domain, 0), opset.version)
        graph = prefixed(model, f'm{i}_')
        nodes += graph.node
        inits += graph.initializer
        for value in graph.input:
            if value.name == 'features':
                features = features or value
            else:
                inputs.append(value)
        for value in graph.output:
            if value.name == f'm{i}_prediction':
                predictions.append(value.name)
            else:
                outputs.append(value)
        assert len(predictions) == i + 1, f'{path}: нет выхода prediction'

    if weights is not None:
        for i, (name, weight) in enumerate(zip(predictions, weights)):
            inits.append(numpy_helper.from_array(np.array(weight, dtype=np.float32), f'weight_{i}'))
            nodes.append(helper.make_node('Mul', [name, f'weight_{i}'], [f'weighted_{i}'],
                                          name=f'weighted_{i}'))
        predictions = [f'weighted_{i}' for i in range(len(predictions))]
    total = predictions[0]
    for i, name in enumerate(predictions[1:], 1):
        out = 'prediction' if weights is not None and i == len(predictions) - 1 else f'sum_{i}'
        nodes.append(helper.make_node('Add', [total, name], [out], name=f'sum_{i}'))
        total = out
    if weights is None:
        inits.append(numpy_helper.from_array(
            np.array(1.0 / len(predictions), dtype=np.float32), 'ensemble_scale'))
        nodes.append(helper.make_node('Mul', [total, 'ensemble_scale'], ['prediction'],
                                      name='ensemble_mean'))
    prediction = helper.make_tensor_value_info('prediction', onnx.TensorProto.FLOAT, [1, 1, 2])

    graph = helper.make_graph(nodes, 'fused_ensemble', [features] + inputs,
                              [prediction] + outputs, inits)
    fused = helper.make_model(
        graph, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()])
    fused.ir_version = onnx.load(args.models[0]).ir_version
    onnx.checker.check_model(fused)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fused, args.out)
    print(f'{args.out}: {len(predictions)} графа, входы '
          f'{[v.name for v in fused.graph.input]}')


if __name__ == '__main__':
    main()
