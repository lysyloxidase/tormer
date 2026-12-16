"""TORmer, step 15: is an effect question in the passive read as an effect question?

"How is Y driven by X?" asks how X acts on Y, just like "How does X drive Y?". The old generator had few such
questions (about 60 for 50 verbs), and one of its open frames taught that "how is Y <word> by X" is a question for
the text. So the model decided verb by verb, and differently in every training run. This script asks the passive
question with 14 verbs about 40 pairs X -> Y from the graph and counts the readings per verb. The last two verbs are
in no list of the grammar. Two controls show whether the change pulled other questions along: "Why is Y inhibited
by X?" is a question for the text in the training data, and "How is Y affected by loss of X?" is a perturbation.

Run:  python evaluation/check_passive.py
"""
from collections import Counter

from tormer.engine import Engine

VERBS = ['controlled', 'regulated', 'affected', 'shaped',          # neutral verbs of the grammar
         'driven', 'activated', 'promoted', 'triggered',            # activating verbs
         'inhibited', 'blocked', 'suppressed', 'dampened',          # inhibiting verbs
         'stabilized', 'sustained']                                 # in no list of the grammar
N_PAIRS = 40


def pairs(G):
    """The first pairs X -> Y of the graph with an activating or inhibiting edge (no compartments)."""
    out = []
    for e in G.edges:
        if e.sign in (1, -1) and e.s != e.o and 'compartment' not in (G.nodes[e.s].t, G.nodes[e.o].t):
            out.append((e.s, e.o))
    return list(dict.fromkeys(out))[:N_PAIRS]


def reading(eng, q):
    ments = eng.link(q)
    return eng.parse(eng.encode_question(q, ments), ments).lf


def main():
    eng = Engine.load()
    G, ps = eng.G, pairs(eng.G)
    be = lambda y: 'are' if G.nodes[y].get('pl') else 'is'
    name = lambda i: G.nodes[i].l
    print('"How is Y <verb> by X?" for %d pairs X -> Y of the graph; right = effect of X on Y' % len(ps))
    print('  %-12s %6s   other readings' % ('verb', 'right'))
    total = 0
    for v in VERBS:
        c = Counter()
        for x, y in ps:
            lf = reading(eng, 'How %s %s %s by %s?' % (be(y), name(y), v, name(x)))
            c['right' if lf.intent == 'EFFECT' and lf.x == x and lf.y == y else lf.intent.lower()] += 1
        total += c['right']
        others = ', '.join('%s %d' % kv for kv in c.most_common() if kv[0] != 'right')
        print('  %-12s %3d/%d   %s' % (v, c['right'], len(ps), others))
    print('  %-12s %3d/%d' % ('all', total, len(ps) * len(VERBS)))

    print('\ncontrols:')
    c = Counter()
    for x, y in ps:
        c[reading(eng, 'Why %s %s inhibited by %s?' % (be(y), name(y), name(x))).intent.lower()] += 1
    print('  %-45s %s' % ('"Why is Y inhibited by X?"', ', '.join('%s %d' % kv for kv in c.most_common())))
    for d, np in ((-1, 'loss of'), (1, 'overexpression of')):
        c = Counter()
        for x, y in ps:
            lf = reading(eng, 'How %s %s affected by %s %s?' % (be(y), name(y), np, name(x)))
            ok = lf.intent == 'PERTURB' and lf.x == x and lf.get('y') == y and lf.dir == d
            c['right' if ok else lf.intent.lower()] += 1
        print('  %-45s %s' % ('"How is Y affected by %s X?"' % np, ', '.join('%s %d' % kv for kv in c.most_common())))


if __name__ == '__main__':
    main()
