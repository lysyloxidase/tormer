"""TORmer, roadmap 1.2: what does the transformer add to its own grammar?

The symbolic reader (src/tormer/language/reader.py) reads a question with the grammar alone, with the frames and phrase
lists that the training questions were made from. A question is inside the grammar when a frame fits it (once the
reader has undone what the generator adds around a frame), and outside the grammar when none does. Three readers:
  model     the transformer with the rules of step 18: how the engine reads by default
  grammar   the symbolic reader alone; where no frame fits, or two frames read the question differently, the engine
            answers from the text passages, so that stand-in counts as a reading (right for a question for the text)
  both      the grammar where exactly one reading fits, the model otherwise
Hypothesis H1 of ROADMAP.md: the transformer reads phrasings outside the grammar that the parser cannot.

Sets: the held-out generated questions (out/test.json; python -m tormer datagen writes it), the hand-written questions
of natural.py to natural6.py (all revealed: development material) and, with --bench, the benchmark (bench/questions.json):
there each question is answered by each reader and the answer is scored; development questions in detail, test
questions as counts only (rule 3 of ROADMAP.md).

Run:  python evaluation/check_reader.py            (half a minute)
      python evaluation/check_reader.py --bench    (a few minutes more)
"""
import json
import os
import signal
import sys
from multiprocessing import Pool

from evaluate import read_right, same
from natural import NATURAL
from natural2 import NATURAL2
from natural4 import NATURAL4
from natural5 import NATURAL5
from natural6 import NATURAL6
from tormer.engine import OUT, Engine, Mention
from tormer.language.reader import unmarked
from tormer.reasoning.solver import LogicalForm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
import score  # noqa: E402

READERS = ('model', 'grammar', 'both')
WORKER: dict = {}


def read_all(eng, q):
    """The three readings of a hand-written question, and what the grammar found."""
    ments = eng.link(q)
    q_ids = eng.encode_question(q, ments)
    out = {}
    for reader, switch in zip(READERS, ('model', 'symbolic', 'both')):
        eng.reader = switch
        out[reader] = eng.read(q, ments, q_ids)
    return out, out['both'].grammar or []


def line(name, rows):
    """One row of the table: inside the grammar (how many with two readings), outside, and the right readings."""
    ins = [r for r in rows if r['found']]
    outs = [r for r in rows if not r['found']]
    cnt = lambda rs, k: sum(r[k] for r in rs)
    return '  %-34s %4d   %4d (%d)  %4d %4d %4d    %4d   %4d %4d %4d' % (
        name, len(rows), len(ins), sum(r['found'] > 1 for r in ins), cnt(ins, 'model'), cnt(ins, 'grammar'), cnt(ins, 'both'),
        len(outs), cnt(outs, 'model'), cnt(outs, 'grammar'), cnt(outs, 'both'))


HEAD = ('  %-34s %4s   %-29s    %s\n  %-34s %4s   %8s  %4s %4s %4s    %4s   %4s %4s %4s' %
        ('', '', 'inside the grammar: read right', 'outside the grammar: read right', '', 'n', 'n (two)', 'model', 'gram', 'both',
         'n', 'model', 'gram', 'both'))


def held_out(eng):
    """The held-out generated questions: the model reads them as evaluate.py does (from the entity tokens alone)."""
    with open(os.path.join(OUT, 'test.json'), encoding='utf-8') as f:
        items = json.load(f)['parse']
    tok, rows = eng.tok, []
    for it in items:
        text, mentions = unmarked(it['q'])
        found = eng.symbolic.read(text, mentions)
        q_ids = tok.encode_marked(it['q'], True)
        lf = eng.parse(q_ids, [Mention(id=tok.ent_id(i), pos=0, len=0, surface='', fuzzy=False) for i in q_ids if tok.is_ent(i)]).lf
        g = found[0][0] if len(found) == 1 else None
        rows.append({'found': len(found), 'model': same(lf, it['lf']), 'grammar': same(g or LogicalForm(intent='TEXT'), it['lf']),
                     'both': same(g or lf, it['lf']), 'q': it['q'], 'gold': it['lf'], 'model_lf': lf})
    return rows


def natural(eng, items):
    rows = []
    for it in items:
        rd, found = read_all(eng, it['q'])
        row = {'found': len(found), 'q': it['q'], 'n': it['n'], 'gold': eng.lf_text(LogicalForm(it['lf']))}
        for k in READERS:
            row[k], row[k + '_lf'] = read_right(it, rd[k].lf), eng.lf_text(rd[k].lf)
        row['frames'] = [f for _, fs in found for f in fs][:1]
        rows.append(row)
    return rows


def start_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def bench_one(it):
    """One benchmark question answered by each reader, scored by bench/score.py."""
    if not WORKER:
        WORKER['eng'], WORKER['m'] = Engine.load(reader='both'), score.Matcher()
        WORKER['sup'] = score.Support(WORKER['m'])
    eng, m, sup = WORKER['eng'], WORKER['m'], WORKER['sup']
    ments = eng.link(it['q'])
    found = eng.symbolic.read(it['q'], [(x.pos, x.len, x.id, x.fuzzy) for x in ments])
    row = {'id': it['id'], 'part': it['part'], 'kind': it['kind'], 'found': len(found)}
    for reader, switch in zip(READERS, ('model', 'symbolic', 'both')):
        eng.reader = switch
        r = score.score(eng, [it], m, sup)[0]
        row[reader], row[reader + '_text'] = r['right'], r['text']
    return row


def main():
    eng = Engine.load(reader='both')
    print('Readings (a reading is right as evaluate.py counts it):\n' + HEAD)
    if os.path.exists(os.path.join(OUT, 'test.json')):
        gen = held_out(eng)
        print(line('held-out generated (out/test.json)', gen))
    else:
        gen = []
        print('  (out/test.json is missing: python -m tormer datagen writes it)')
    sets = [('natural.py', NATURAL), ('natural2.py', NATURAL2), ('natural4.py', NATURAL4), ('natural5.py', NATURAL5),
            ('natural6.py', NATURAL6)]
    every = []
    for name, items in sets:
        rows = natural(eng, items)
        every += [dict(r, set=name) for r in rows]
        print(line('hand-written, ' + name, rows))
    print(line('hand-written, all', every))
    ins = [r for r in every if r['found']]
    print('\nInside the grammar, where the model and the grammar read differently (development material):')
    for r in ins:
        if r['model_lf'] != r['grammar_lf']:
            print('  %s #%d %s\n      model %s %s   grammar %s %s   (frame "%s")' % (
                r['set'], r['n'], r['q'], r['model_lf'], 'right' if r['model'] else 'wrong', r['grammar_lf'],
                'right' if r['grammar'] else 'wrong', r['frames'][0] if r['frames'] else '-'))
    wrong = [r for r in gen if r['found'] and not r['model']]
    print('\nHeld-out generated questions inside the grammar that the model reads wrong: %d' % len(wrong))
    for r in wrong:
        print('  %s\n      model %s   expected %s' % (eng.real.plain(r['q']), eng.lf_text(r['model_lf']), eng.lf_text(LogicalForm(r['gold']))))
    outs = [r for r in every if not r['found']]
    print('\nOutside the grammar, the model reads %d of %d right; the questions it reads wrong:' % (sum(r['model'] for r in outs), len(outs)))
    for r in outs:
        if not r['model']:
            print('  %s #%d %s\n      model %s   expected %s' % (r['set'], r['n'], r['q'], r['model_lf'], r['gold']))
    if '--bench' in sys.argv:
        items = score.load()
        with Pool(os.cpu_count() or 1, initializer=start_worker) as pool:
            rows = pool.map(bench_one, items, 2)
        print('\nThe benchmark: answers scored right by bench/score.py (graph and text questions; outside questions: abstained)')
        print(HEAD.replace('read right', 'right     '))
        for part in ('dev', 'test'):
            for kind in ('graph', 'text', 'outside'):
                print(line('%s, %s' % (part, kind), [r for r in rows if r['part'] == part and r['kind'] == kind]))
        print('\nDevelopment questions whose answer is right with one reader and not with another:')
        for r in rows:
            if r['part'] == 'dev' and len({r[k] for k in READERS}) > 1:
                print('  %s [%s, %s the grammar] %s' % (r['id'], r['kind'], 'inside' if r['found'] else 'outside',
                                                         '  '.join('%s %s' % (k, 'right' if r[k] else 'not') for k in READERS)))


if __name__ == '__main__':
    main()
