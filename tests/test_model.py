"""The transformer: its forward pass against stored scores, and a gradient check of the training code."""
from math import isclose

import golden
from tormer.knowledge.base import KB
from tormer.training.train import gradient_check


def close(a, b):
    return isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def test_forward_pass_gives_the_stored_scores(eng):
    """The trained model in out/model.json, on a fixed input, against tests/data/model.json."""
    want, have = golden.load('model.json'), golden.model_scores(eng.model, eng)
    assert have['ids'] == want['ids'], 'the tokenizer changed'
    assert [b[:2] for b in have['best']] == [b[:2] for b in want['best']], 'the best next tokens changed'
    assert all(close(a[2], b[2]) for a, b in zip(have['best'], want['best']))
    assert close(have['mean'], want['mean']) and close(have['loss'], want['loss'])


def test_cached_steps_give_the_same_scores_as_a_fresh_read(eng):
    """Reading a sequence at once and step by step must give the same scores (the key and value cache)."""
    m, ids = eng.model, golden.load('model.json')['ids']
    _, at_once = m.read(ids)
    st, _ = m.read(ids[:4])
    for t in ids[4:]:
        step = m.step(t, st)
    assert all(close(a, b) for a, b in zip(at_once, step))


def test_gradients_of_the_training_code(eng):
    """train.py's backward pass against gradients measured by nudging weights, and its loss against model.py's,
    on six short sequences of the passages (the last tokens of each count as the answer)."""
    seqs = [(eng.tok.encode(c.t)[:30], 24) for c in KB.chunks[:6]]
    loss, step_loss, n, weights, worst = gradient_check(seqs, len(eng.tok.vocab), eng.model.C)
    assert weights == 90 and n > 0
    assert abs(loss - step_loss) < 1e-8
    assert worst < 1e-5


BASE_CFG = {'V': 1841, 'C': 128, 'D': 64, 'L': 3, 'H': 4, 'F': 128}


def test_the_variants_keep_the_parameter_count_of_the_base_architecture():
    """Roadmap 2.4 compares the variants at the same size: F is widened or narrowed where a switch moves the count by
    more than 0.5 %. The base architecture is untouched: 225,216 parameters, F = 128, the matrices of step 8."""
    from tormer.model.model import ARCH, count_params, ffn_width, init_params, n_params
    assert ffn_width(BASE_CFG) == 128 and count_params(BASE_CFG) == 225216
    base = init_params(BASE_CFG, 1)
    assert n_params(base) == 225216 and 'wpe' in base and 'l0.w3' not in base and len(base['lnf']) == 2
    widths = {('rope',): 149, ('rms',): 128, ('swiglu',): 85, ARCH: 100}
    for switches, F in widths.items():
        cfg = BASE_CFG | {k: 1 for k in switches}
        cfg['F'] = ffn_width(cfg)
        assert cfg['F'] == F, switches
        P = init_params(cfg, 1)
        assert n_params(P) == count_params(cfg) and abs(n_params(P) - 225216) <= 0.005 * 225216, switches
        assert ('wpe' in P) != ('rope' in switches) and ('l0.w3' in P) == ('swiglu' in switches)
        assert len(P['lnf']) == (1 if 'rms' in switches else 2)


def test_rope_turns_queries_and_keys_so_that_only_their_distance_counts():
    from tormer.knowledge.base import Rng
    from tormer.model.model import Model, init_params
    cfg = {'V': 20, 'C': 32, 'D': 16, 'L': 1, 'H': 2, 'F': 32, 'rope': 1}
    m, rng = Model(cfg, init_params(cfg, 2)), Rng(4)
    q, k = [rng.normal() for _ in range(8)], [rng.normal() for _ in range(8)]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert close(dot(m.rotate(q, 3), m.rotate(k, 1)), dot(m.rotate(q, 12), m.rotate(k, 10)))
    assert not close(dot(m.rotate(q, 3), m.rotate(k, 1)), dot(m.rotate(q, 3), m.rotate(k, 2)))
    assert close(dot(m.rotate(q, 7), m.rotate(q, 7)), dot(q, q))            # a rotation keeps the length


def test_silu_never_overflows():
    from tormer.model.model import silu
    assert silu(-1000.0) == 0.0 and silu(1000.0) == 1000.0 and close(silu(1.0), 1.0 / (1.0 + 2.718281828459045 ** -1))
