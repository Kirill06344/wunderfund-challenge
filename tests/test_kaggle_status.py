"""Опрос статуса ядра: сетевой сбой — не падение, отмена и пропажа — конец, метки ядер не теряются."""
from tools import kaggle_train


NETWORK_FAILURE = 'Traceback (most recent call last):\nNameResolutionError: api.kaggle.com\n'
GONE = "Cannot access kernel 'owner/kernel' (Permission 'kernels.get' was denied)."


def response(status):
    return f'owner/kernel has status "KernelWorkerStatus.{status}"'


def test_wait_recovers_from_network_failure(monkeypatch):
    replies = iter([NETWORK_FAILURE, response('QUEUED'), response('RUNNING'), response('COMPLETE')])
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        return next(replies)

    monkeypatch.setattr(kaggle_train, 'run', run)
    monkeypatch.setattr(kaggle_train.time, 'sleep', lambda _: None)
    assert kaggle_train.wait('owner/kernel', 1, 1, None) == response('COMPLETE')
    assert len(calls) == 4


def test_wait_returns_actual_worker_error(monkeypatch):
    monkeypatch.setattr(kaggle_train, 'run', lambda *args, **kwargs: response('ERROR'))
    assert kaggle_train.wait('owner/kernel', 1, 1, None) == response('ERROR')


def test_wait_stops_on_cancel(monkeypatch):
    monkeypatch.setattr(kaggle_train, 'run', lambda *args, **kwargs: response('CANCEL_ACKNOWLEDGED'))
    assert kaggle_train.wait('owner/kernel', 1, 1, None) == response('CANCEL_ACKNOWLEDGED')


def test_network_failure_keeps_active_marker_and_blocks_incompatible_upload(tmp_path, monkeypatch):
    marker = tmp_path / 'kernel'
    marker.write_text('owner/kernel old_hash')
    monkeypatch.setattr(kaggle_train, 'ACTIVE', tmp_path)
    monkeypatch.setattr(kaggle_train, 'run', lambda *args, **kwargs: NETWORK_FAILURE)
    assert kaggle_train.queued_kernels(None, 'new_hash') == ['owner/kernel']
    assert marker.exists()
    assert kaggle_train.queued_kernels(None, 'old_hash') == []
    assert marker.exists()
    monkeypatch.setattr(kaggle_train, 'run', lambda *args, **kwargs: response('COMPLETE'))
    assert kaggle_train.queued_kernels(None, 'new_hash') == []
    assert not marker.exists()


def test_gone_kernel_drops_marker(tmp_path, monkeypatch):
    marker = tmp_path / 'kernel'
    marker.write_text('owner/kernel old_hash -')
    monkeypatch.setattr(kaggle_train, 'ACTIVE', tmp_path)
    monkeypatch.setattr(kaggle_train, 'run', lambda *args, **kwargs: GONE)
    assert kaggle_train.queued_kernels(None, 'new_hash') == []
    assert not marker.exists()


def test_status_asked_with_launching_account_token(tmp_path, monkeypatch):
    (tmp_path / 'a').write_text('runner/a old_hash /tokens/runner')
    (tmp_path / 'b').write_text('owner/b old_hash -')
    tokens = {}

    def run(*args, token=None, **kwargs):
        tokens[args[2]] = token
        return response('QUEUED')

    monkeypatch.setattr(kaggle_train, 'ACTIVE', tmp_path)
    monkeypatch.setattr(kaggle_train, 'run', run)
    assert kaggle_train.queued_kernels('/tokens/other', 'new_hash') == ['runner/a', 'owner/b']
    assert tokens == {'runner/a': '/tokens/runner', 'owner/b': None}
