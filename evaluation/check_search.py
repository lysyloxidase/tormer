"""TORmer, step 16: does the trained search (retriever.py) help to put the right passage first?

The search fuses rankings by reciprocal rank fusion: vectors and BM25, and now a third one from the search trained in
retriever.py, when out/retriever.json exists. This script counts first hits without and with the trained ranking
(the card penalty of step 14 stays on) on five sets of questions:
  - questions about passages from the training data: the trained search learnt from them, so they only show that it
    learnt them;
  - questions the generator held out: the trained search never saw them, but they are written like the ones it saw;
  - the questions for the text in natural.py, natural2.py, natural3.py and natural4.py (development material);
  - the questions for the text in natural5.py, a new test written after everything was decided (step 17).

Run:  python evaluation/check_search.py              (counts only)
      python evaluation/check_search.py --reveal     (also the new test questions whose right passage did not come
                                                      first)
"""
import json
import os
import sys

from natural import NATURAL
from natural2 import NATURAL2
from natural3 import NATURAL3
from natural4 import NATURAL4
from natural5 import NATURAL5
from tormer.engine import OUT, Engine
from tormer.knowledge.base import Rng, read_bin


def training_questions(eng, n=1500):
    """Questions about passages from the training data, as (question, {id of the right record})."""
    S, by_text = eng.S, {r.text: r.id for r in eng.vdb.recs}
    seqs, _, _ = read_bin(os.path.join(OUT, 'train.bin'))
    out = []
    for t, _ in seqs:
        if t[0] == S['<rag>']:
            iq, ia = t.index(S['<q>']), t.index(S['<a>'])
            p = eng.tok.decode(t[1:iq])
            if p in by_text:
                out.append((eng.tok.decode(t[iq + 1:ia]), {by_text[p]}))
    Rng(5).shuffle(out)
    return out[:n]


def first(eng, q):
    hits = eng.retrieve(q, eng.link(q), 1)
    return hits[0].rec.id if hits else None


def main():
    eng = Engine.load()
    trained = eng.vdb.learned
    if not trained:
        print('There is no trained search yet (out/retriever.json): run  python -m tormer retriever  first.')
        return
    with open(os.path.join(OUT, 'test.json'), encoding='utf-8') as f:
        held = [(eng.real.plain(t['q']), {t['pid']}) for t in json.load(f)['rag']]
    text = lambda items: [(t['q'], set(t['lf']['chunk'])) for t in items if t['lf']['intent'] == 'TEXT']
    sets = [('questions from the training data', training_questions(eng)),
            ('questions the generator held out', held),
            ('hand-written, natural.py + natural2.py', text(NATURAL + NATURAL2)),
            ('hand-written, natural3.py', [(t['q'], set(t['chunk'])) for t in NATURAL3]),
            ('hand-written, natural4.py', text(NATURAL4)),
            ('new test questions (natural5.py)', text(NATURAL5))]
    print('how often the right passage comes first          without the trained search   with it')
    for name, qs in sets:
        counts = []
        for learned in (None, trained):
            eng.vdb.learned = learned
            counts.append(sum(first(eng, q) in gold for q, gold in qs))
        print('  %-40s %5d of %-4d %13d of %d' % (name, counts[0], len(qs), counts[1], len(qs)))
    if '--reveal' in sys.argv:
        print('\nnew test questions whose right passage did not come first (with the trained search):')
        for t in NATURAL5:
            if t['lf']['intent'] == 'TEXT':
                got = first(eng, t['q'])
                if got not in t['lf']['chunk']:
                    print('  #%d %s  ->  %s (right: %s)' % (t['n'], t['q'], got, ', '.join(t['lf']['chunk'])))


if __name__ == '__main__':
    main()
