"""The stored results that the regression tests compare with (tests/data/), and how they are computed.

When a change is meant to alter them, run  python tests/make_data.py  and read the diff of tests/data/ before you
commit it: the diff shows which answers, signs or scores the change altered.
"""
import json
import os

from tormer.engine import Engine
from tormer.graph.graph import Graph
from tormer.model.model import Model

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
SCORES_TEXT = 'Rapamycin binds FKBP12, and the complex'      # the model's input for the forward-pass test


def load(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as f:
        return json.load(f)


def save(name, obj):
    with open(os.path.join(DATA, name), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write('\n')


def sign_table(G: Graph) -> dict:
    """The net sign of the main route from every entity to every other one: one string per entity, one character per
    entity in the same order (+ activates, - inhibits, . no route)."""
    ids = list(G.nodes)
    rows = {}
    for x in ids:
        cells = []
        for y in ids:
            r = G.routes(x, y)
            cells.append('.' if r is None else '+' if r.main.sign > 0 else '-')
        rows[x] = ''.join(cells)
    return {'entities': ids, 'rows': rows}


def report_lines(eng: Engine, q: str) -> list[str]:
    """The engine's full report on a question, without the line that gives the time it took."""
    return [line for line in eng.report(eng.answer(q)).split('\n') if not line.startswith('time:')]


def model_scores(model: Model, eng: Engine) -> dict:
    """What the model computes for a fixed input: the ten best next tokens with their scores, the mean of all
    scores, and the loss of the whole sequence."""
    ids = [eng.S['<lm>']] + eng.tok.encode(SCORES_TEXT)
    _, scores = model.read(ids)
    assert scores is not None
    best = sorted(range(len(scores)), key=lambda i: -scores[i])[:10]
    return {'text': SCORES_TEXT, 'ids': ids, 'best': [[i, eng.tok.vocab[i], scores[i]] for i in best],
            'mean': sum(scores) / len(scores), 'loss': model.loss(ids, 1)}
