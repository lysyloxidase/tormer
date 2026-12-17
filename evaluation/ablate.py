"""TORmer, roadmap 1.3: what does each part of the engine contribute?

Each row turns one part off and answers every question again (docs/adr/009-ablations.md). Measured on:
  - the hand-written questions of natural.py to natural6.py, all revealed and so development material: read = the
    reading is right, route = the answer took the right route (the graph plan of the right reading, or the right
    passage), both as evaluate.py counts them;
  - the benchmark (bench/questions.json), scored by bench/score.py: right answers to graph and text questions,
    abstentions on questions outside the knowledge base, and claims supported by the knowledge base. Development
    questions are named when they change; test questions are counts only (rule 3 of ROADMAP.md).
One model: until item 2.2 gives the range across seeds, a difference of a few questions can be noise.

Run:  python evaluation/ablate.py          (all processor cores; a few minutes)
"""
import os
import signal
import sys
from multiprocessing import Pool

from evaluate import natural_score
from natural import NATURAL
from natural2 import NATURAL2
from natural4 import NATURAL4
from natural5 import NATURAL5
from natural6 import NATURAL6
from tormer.engine import Engine

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
import score  # noqa: E402

ROWS = [('everything on (the step-18 engine)', {}),
        ('without the rule of step 17 (why: the text)', {'why_text': False}),
        ('without the rules of step 18 (wording, by what)', {'wording': False, 'by_what': False}),
        ('without the rules of steps 17 and 18', {'why_text': False, 'wording': False, 'by_what': False}),
        ('without the trained search', {'learned': False}),
        ('without the plan check', {'check': False}),
        ('without the graph (text answers only)', {'graph': False}),
        ('without the text (graph answers only)', {'text': False}),
        ('the grammar reads instead of the model', {'reader': 'symbolic'}),
        ('without the transformer (templates, overlap)', None)]
WORKER: dict = {}


def start_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # Ctrl+C is left to the main process


def engine(k):
    """The engine of row k; a worker keeps one engine at a time."""
    if WORKER.get('row') != k:
        kw = ROWS[k][1]
        WORKER['row'], WORKER['eng'] = k, Engine(None) if kw is None else Engine.load(**kw)
    if 'matcher' not in WORKER:
        WORKER['matcher'] = score.Matcher()
        WORKER['support'] = score.Support(WORKER['matcher'])
    return WORKER['eng']


def one(task):
    k, kind, it = task
    eng = engine(k)
    if kind == 'natural':
        r = natural_score(eng, it)
        return {'key': '%s #%d' % (it['set'], it['n']), 'read': r['parse'], 'route': r['route']}
    row = score.score(eng, [it], WORKER['matcher'], WORKER['support'])[0]
    return {'key': it['id'], 'part': it['part'], 'kind': it['kind'], 'right': row['right'], 'claims': row['claims'],
            'supported': row['supported']}


def cells(rows, part):
    """Right graph and text answers, abstentions outside, supported claims: for one part of the benchmark."""
    out = []
    for kind in ('graph', 'text', 'outside'):
        rs = [r for r in rows if r['part'] == part and r['kind'] == kind]
        out.append('%d/%d' % (sum(r['right'] for r in rs), len(rs)))
    rs = [r for r in rows if r['part'] == part]
    return out + ['%d/%d' % (sum(r['supported'] for r in rs), sum(r['claims'] for r in rs))]


def main():
    sets = [('natural', NATURAL), ('natural2', NATURAL2), ('natural4', NATURAL4), ('natural5', NATURAL5), ('natural6', NATURAL6)]
    naturals = [dict(it, set=name) for name, items in sets for it in items]
    bench = score.load()
    print('%-48s %-13s %-31s %s' % ('', 'natural*.py', 'benchmark, development', 'benchmark, test (counts only)'))
    print('%-48s %5s %6s  %5s %5s %5s %7s   %5s %5s %5s %7s' % ('', 'read', 'route', 'graph', 'text', 'out', 'claims',
                                                              'graph', 'text', 'out', 'claims'))
    results = []
    with Pool(os.cpu_count() or 1, initializer=start_worker) as pool:
        for k, (name, _) in enumerate(ROWS):
            res = pool.map(one, [(k, 'natural', it) for it in naturals] + [(k, 'bench', it) for it in bench], 4)
            nat, ben = res[:len(naturals)], res[len(naturals):]
            results.append((nat, ben))
            print('%-48s %5d %6d  %5s %5s %5s %7s   %5s %5s %5s %7s' % (
                name, sum(r['read'] for r in nat), sum(r['route'] for r in nat), *cells(ben, 'dev'), *cells(ben, 'test')),
                flush=True)
    print('\n(natural*.py: %d questions; benchmark: graph and text questions answered right, questions outside the knowledge base\n'
          'abstained, claims supported by the knowledge base)' % len(naturals))
    print('\nAgainst the first row: hand-written routes gained (+) and lost (-), and the development benchmark questions that change:')
    nat0, ben0 = results[0]
    for (name, _), (nat, ben) in zip(ROWS[1:], results[1:]):
        gain = sum(r['route'] and not a['route'] for r, a in zip(nat, nat0))
        lose = sum(a['route'] and not r['route'] for r, a in zip(nat, nat0))
        flips = ['%s%s' % ('+' if r['right'] else '-', r['key']) for r, a in zip(ben, ben0)
                 if r['part'] == 'dev' and r['right'] != a['right']]
        print('  %-46s routes +%d -%d   benchmark %s' % (name, gain, lose, ' '.join(flips) or 'no change'))


if __name__ == '__main__':
    main()
