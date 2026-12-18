"""The PyTorch training backend against train.py (roadmap 2.1), and the variants of the architecture against model.py
(roadmap 2.4), in float64 on the processor. Skipped without PyTorch (it is installed only for this backend) and without
out/train.bin (python -m tormer datagen writes it)."""
import argparse
import json
import os

import pytest

from tormer.knowledge.base import Rng
from tormer.model.model import Model, ffn_width, init_params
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


VARIANTS = [{}, {'rope': 1}, {'rms': 1}, {'swiglu': 1}, {'rope': 1, 'rms': 1, 'swiglu': 1}]


@pytest.mark.parametrize('switches', VARIANTS, ids=lambda c: '+'.join(c) or 'base')
def test_the_forward_pass_of_pytorch_gives_the_loss_of_model_py(switches):
    """The same random weights, larger than at the start so that every part counts, and two sequences of different
    length: the loss of train_torch's batched pass and that of model.py's token-by-token pass agree to rounding."""
    cfg = {'V': 40, 'C': 24, 'D': 16, 'L': 2, 'H': 2, 'F': 32} | switches
    cfg['F'] = ffn_width(cfg)
    rng = Rng(9)
    P = {k: [[0.5 * rng.normal() for _ in row] for row in m] for k, m in init_params(cfg, 5).items()}
    seqs = [([int(rng.rnd() * cfg['V']) for _ in range(n)], astart) for n, astart in ((22, 6), (13, 1))]
    m = Model(cfg, P)
    want = sum(m.loss(toks, astart) * (len(toks) - astart) for toks, astart in seqs)
    loss, _, n = TT.Net(P, cfg, torch.device('cpu'), torch.float64).forward(seqs)
    assert n == sum(len(toks) - astart for toks, astart in seqs)
    assert abs(float(loss.detach()) - want) < 1e-10 * want


def test_a_variant_trains_and_saves_its_switches(tmp_path, monkeypatch):
    monkeypatch.setattr(TT, 'OUT', str(tmp_path))
    for name in ('train.bin', 'val.bin'):
        (tmp_path / name).write_bytes(open(os.path.join(OUT, name), 'rb').read())
    a = argparse.Namespace(steps=4000, tokens=512, lr=4e-3, width=64, layers=3, heads=4, seed=3, val=20, every=0,
                           device='cpu', double=True, save=True, name='variant', rope=True, rms=True, swiglu=True)
    info = TT.train(a, until=2)
    with open(info['model'], encoding='utf-8') as f:
        model = json.load(f)
    assert {k: model['config'].get(k) for k in ('rope', 'rms', 'swiglu', 'F')} == {'rope': 1, 'rms': 1, 'swiglu': 1, 'F': 100}
    assert 'wpe' not in model['params'] and 'l2.w3' in model['params'] and 0 < info['val_loss'] < 8
