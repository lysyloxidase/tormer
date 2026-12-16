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
