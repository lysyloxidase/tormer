"""The PyTorch training backend against train.py (roadmap 2.1), in float64 on the processor. Skipped without PyTorch
(it is installed only for this backend) and without out/train.bin (python -m tormer datagen writes it)."""
import argparse
import json
import os

import pytest

from tormer.paths import OUT

torch = pytest.importorskip('torch')
from tormer.training import train_torch as TT  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(OUT, 'train.bin')),
                                reason='out/train.bin is missing: python -m tormer datagen')


def test_one_step_agrees_with_train_py_to_rounding():
    d = TT.one_step(2, 1)
    assert d['tokens'] == 0 and max(d['loss'], d['gradients'], d['weights']) < 1e-12, d


def test_the_first_hundred_steps_print_what_train_py_printed():
    with open(TT.REFERENCE, encoding='utf-8') as f:
        want = json.load(f)['runs']['2']
    a = argparse.Namespace(steps=2000, tokens=2048, lr=4e-3, width=64, layers=3, heads=4, seed=2, val=300, every=0,
                           device='cpu', double=True, save=False, name='test')
    got: list[str] = []
    TT.train(a, got.append, until=100)
    assert got == want[:11]
