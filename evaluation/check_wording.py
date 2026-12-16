"""TORmer, step 18: does the wording decide where the model alone is unsure?

Two things the model gets wrong in some training runs and right in others, however much data it sees:
  - the direction of a perturbation in phrases it saw rarely ("when X is missing", "when cells are given X",
    "Y phosphorylation under hypoxia", "high X levels"). The grammar that wrote the training data knows the direction
    of each of its phrases, so while reading the question the engine now takes the direction from the phrase it
    finds next to X; only where no phrase of the grammar fits does the model decide alone;
  - "By what is Y activated?", which the model reads backwards ("what does Y activate?"). A question that starts with
    "by what", "by which" or "by whom" can only ask for the regulators of Y, its kinases, or something in the text, so
    only those readings are left open while reading it.
For families of questions built from the graph (up to 40 each), the readings of the model alone and of the engine.

Run:  python evaluation/check_wording.py
"""
from collections import Counter

from evaluate import same
from tormer.engine import Engine

N = 40


def main():
    eng = Engine.load()
    G = eng.G
    lab = lambda i: G.nodes[i].l
    usable = lambda i: G.nodes[i].t != 'compartment'
    drugs = [i for i, n in G.nodes.items() if n.t == 'drug']
    states = [i for i, n in G.nodes.items() if n.t == 'state']
    prots = list(dict.fromkeys(e.s for e in G.edges if usable(e.s) and G.nodes[e.s].t in ('protein', 'complex')))[:N]
    ys = list(dict.fromkeys(e.o for e in G.edges if usable(e.o) and G.nodes[e.o].t in ('protein', 'complex', 'process')))[:14]
    pos = list(dict.fromkeys(e.o for e in G.edges if e.sign == 1 and usable(e.o)))[:N]
    neg = list(dict.fromkeys(e.o for e in G.edges if e.sign == -1 and usable(e.o)))[:N]
    py = [(x, ys[k % len(ys)]) for k, x in enumerate(prots) if ys[k % len(ys)] != x]
    P = lambda x, d, y=None: dict({'intent': 'PERTURB', 'x': x, 'dir': d}, **({'y': y} if y else {}))
    families = [
        ('the direction of a perturbation', None, None, None),
        ('What happens to Y when cells are given <drug>?', [(d, y) for d in drugs for y in ys[:8]],
         lambda x, y: 'What happens to %s when cells are given %s?' % (lab(y), lab(x)), lambda x, y: P(x, 1, y)),
        ('What are the effects of <drug> treatment?', [(d,) for d in drugs],
         lambda x: 'What are the effects of %s treatment?' % lab(x), lambda x: P(x, 1)),
        ('What happens to Y when X is missing?', py, lambda x, y: 'What happens to %s when %s is missing?' % (lab(y), lab(x)), lambda x, y: P(x, -1, y)),
        ('What goes wrong when X is missing?', [(x,) for x in prots], lambda x: 'What goes wrong when %s is missing?' % lab(x), lambda x: P(x, -1)),
        ('What happens to Y phosphorylation under <state>?', [(s, y) for s in states for y in ys[:13]],
         lambda x, y: 'What happens to %s phosphorylation under %s?' % (lab(y), lab(x)), lambda x, y: P(x, 1, y)),
        ('What follows from high X levels?', [(x,) for x in prots], lambda x: 'What follows from high %s levels?' % lab(x), lambda x: P(x, 1)),
        ('What happens to Y when X is inhibited?  (control)', py, lambda x, y: 'What happens to %s when %s is inhibited?' % (lab(y), lab(x)), lambda x, y: P(x, -1, y)),
        ('"by what" questions', None, None, None),
        ('By what is Y activated?', [(y,) for y in pos], lambda y: 'By what is %s activated?' % lab(y), lambda y: {'intent': 'IN', 'y': y, 'filter': 1}),
        ('By what is Y inhibited?', [(y,) for y in neg], lambda y: 'By what is %s inhibited?' % lab(y), lambda y: {'intent': 'IN', 'y': y, 'filter': -1}),
        ('By which proteins is Y regulated?', [(y,) for y in pos], lambda y: 'By which proteins is %s regulated?' % lab(y), lambda y: {'intent': 'IN', 'y': y, 'filter': 0}),
        ('What is activated by X?  (control)', [(x,) for x in prots], lambda x: 'What is activated by %s?' % lab(x), lambda x: {'intent': 'OUT', 'x': x, 'filter': 1}),
    ]
    print('%-52s %13s %13s' % ('', 'model alone', 'with wording'))
    for name, inst, make_q, make_gold in families:
        if inst is None:
            print('\n' + name + ':')
            continue
        qs = list({make_q(*a): a for a in reversed(inst)}.items())[::-1]
        right, why = [0, 0], Counter()
        for q, a in qs:
            ments = eng.link(q)
            ids = eng.encode_question(q, ments)
            for k, text in enumerate((None, q)):        # without the question's words, then with them
                lf = eng.parse(ids, ments, text).lf
                ok = same(make_gold(*a), lf)
                right[k] += ok
                if k == 1 and not ok:
                    why[eng.lf_text(lf).split('(')[0]] += 1
        others = ', '.join('%s %d' % kv for kv in why.most_common())
        print('  %-50s %6d/%-6d %6d/%-6d %s' % (name, right[0], len(qs), right[1], len(qs), others[:40]))


if __name__ == '__main__':
    main()
