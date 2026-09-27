"""YAML-конфиги: наследование, проверка ключей, разворот в CLI; все configs/ валидны."""
from pathlib import Path

import pytest

from conftest import ROOT
from training.config import load_config, train_argv
from training.train import build_parser


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_extends_merges_and_slug_is_own(tmp_path):
    write(tmp_path / 'base.yaml', 'kaggle: {data_slug: a}\ntrain: {arch: lstm, hidden: 96, seq_weight: true}\n')
    child = write(tmp_path / 'x.yaml', 'extends: base.yaml\ntrain: {hidden: 64, lr: 5e-4}\n')
    config = load_config(child)
    assert config['train'] == {'arch': 'lstm', 'hidden': 64, 'seq_weight': True, 'lr': '5e-4'}
    assert config['kaggle']['data_slug'] == 'a'
    assert config['slug'] == f'wnn-{tmp_path.name}-x'
    argv = train_argv(build_parser(), config['train'])
    args = build_parser().parse_args(argv)
    assert (args.hidden, args.lr, args.seq_weight, args.arch) == (64, 5e-4, True, 'lstm')


def test_unknown_key_fails(tmp_path):
    bad = write(tmp_path / 'bad.yaml', 'train: {hiden: 96}\n')
    with pytest.raises(ValueError, match='hiden'):
        train_argv(build_parser(), load_config(bad)['train'])


def test_launch_keys_are_not_config(tmp_path):
    bad = write(tmp_path / 'bad.yaml', 'train: {data: /tmp}\n')
    with pytest.raises(ValueError, match='запуск'):
        train_argv(build_parser(), load_config(bad)['train'])


@pytest.mark.parametrize('path', sorted((ROOT / 'configs').rglob('*.yaml')),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_every_config_parses(path):
    config = load_config(path)
    build_parser().parse_args(train_argv(build_parser(), config['train']))
