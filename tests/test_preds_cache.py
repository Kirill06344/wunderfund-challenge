"""Кэш выгрузок прогнозов: переиспользуется только результат из тех же файлов."""
import numpy as np
import pytest

from tools import dump_preds


def test_cache_reused_only_from_same_sources(tmp_path):
    graph = tmp_path / 'model_last.onnx'
    graph.write_bytes(b'weights v1')
    target = tmp_path / 'run.npy'
    source = dump_preds.fingerprint(graph)
    assert not dump_preds.cached(target, source)
    np.save(target, np.zeros((3, 2), np.float32))
    dump_preds.record(target, source)
    assert dump_preds.cached(target, source)
    graph.write_bytes(b'weights v2')   # переобученный прогон под тем же слагом
    with pytest.raises(SystemExit, match='других файлов'):
        dump_preds.cached(target, dump_preds.fingerprint(graph))


def test_cache_without_sidecar_is_reused_as_before(tmp_path):
    """Выгрузки до 02.10 без хэша источников переиспользуются, как раньше (с предупреждением)."""
    graph = tmp_path / 'model.onnx'
    graph.write_bytes(b'x')
    target = tmp_path / 'legacy.npy'
    np.save(target, np.zeros((3, 2), np.float32))
    assert dump_preds.cached(target, dump_preds.fingerprint(graph))
