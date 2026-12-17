"""TORmer, step 11: measuring the trained model. Every number is counted on material the model did not see
in training: synthetic questions and answer plans that were held out, plans with altered facts, questions
about passages, and questions written by hand (natural.py to natural5.py: development material by now).

Run:  python evaluation/evaluate.py                    (development half of natural.py)
      python evaluation/evaluate.py --final            (also the other half, natural2.py, natural4.py, natural5.py,
                                                        and how many of the questions of the newest test,
                                                        natural6.py, come out right, without saying which)
      python evaluation/evaluate.py --final --reveal   (also lists the new test questions that went wrong: use it
                                                        once, at the very end)
      --before-step18                                  (with either: the engine reads questions as it did before
                                                        step 18, without directions from the wording and without
                                                        the "by what" rule)
"""
import json
import os
import signal
import sys
import time
from multiprocessing import Pool

from natural import NATURAL
from natural2 import NATURAL2
from natural4 import NATURAL4
from natural5 import NATURAL5
from natural6 import NATURAL6
from tormer.engine import OUT, Engine, Mention, split_sents
from tormer.reasoning.solver import LogicalForm

FIELDS = (('intent', ''), ('x', ''), ('y', ''), ('claim', 0), ('dir', 0), ('filter', 0), ('type', ''))
ENGINE = None


def start_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # Ctrl+C is left to the main process


def same(a, b):
    """Two logical forms are the same when all their fields agree (a missing field counts as empty)."""
    return all((a.get(k) or d) == (b.get(k) or d) for k, d in FIELDS)


def read_right(it, lf):
    """Whether a hand-written question was read right: a question for the text must be read as one (or as one of the
    other readings it accepts), a question outside the pathway as OOD, any other as its logical form or an accepted one."""
    gold = [it['lf']] + it.get('alt', [])
    if it['lf']['intent'] == 'TEXT':
        return lf.intent == 'TEXT' or any(same(g, lf) for g in gold[1:])
    if it['lf']['intent'] == 'OOD':
        return lf.intent == 'OOD'
    return any(same(g, lf) for g in gold)


def natural_score(eng, it):
    """A hand-written question through the whole pipeline: whether it was read right, and whether the answer took the
    right route (the graph plan of the right reading, or the right passage)."""
    r, gold = eng.answer(it['q']), [it['lf']] + it.get('alt', [])
    lf = r.parse.lf
    parse_ok = read_right(it, lf)
    if it['lf']['intent'] == 'TEXT':
        route_ok = r.mode == 'RAG' and r.passage.id in it['lf']['chunk']
        if lf.intent != 'TEXT' and parse_ok:                        # a reading for the graph that answers it too
            route_ok = r.mode in ('KAG', 'DEFINE') and any(same(g, r.lf) for g in gold[1:])
    elif it['lf']['intent'] == 'OOD':
        route_ok = r.mode == 'OOD'
    else:
        route_ok = parse_ok and r.mode in ('KAG', 'DEFINE') and any(same(g, r.lf) for g in gold)
    # unsure of the sign or the direction, the engine gave both lists or both directions: not the exact answer,
    # but one that contains it
    both = bool(r.broadened) and r.mode == 'KAG' and any(same(g, LogicalForm(r.lf, filter=g.get('filter'), dir=g.get('dir'))) for g in gold)
    route_ok = route_ok and not r.broadened
    fail = None if parse_ok and route_ok else '#%d %s  ->  %s (%d%%, %s%s)' % (
        it['n'], it['q'], eng.lf_text(lf), round(100 * r.parse.p_intent), r.mode,
        ', both %s given' % ('directions' if lf.intent == 'PERTURB' else 'lists') if both else '')
    return {'n': 1, 'parse': parse_ok, 'route': route_ok, 'both': both, 'checked': bool(r.verify and r.verify.ok), 'fail': fail}


def every(items, n):
    """At most about n items, evenly spread."""
    step = -(-len(items) // n)
    return items if len(items) <= n else items[::step]


def one(task):
    """Evaluates one item in a worker process. Returns a dict of counters."""
    global ENGINE
    kind, it, path, kw = task
    eng = ENGINE = ENGINE or Engine.load(path, **kw)
    tok, S = eng.tok, eng.S
    if kind == 'parse':                                  # a synthetic question -> logical form
        q_ids = tok.encode_marked(it['q'], True)
        # a synthetic question has entity tokens but no text: without the text the parser reads only the ids
        p = eng.parse(q_ids, [Mention(id=tok.ent_id(i), pos=0, len=0, surface='', fuzzy=False) for i in q_ids if tok.is_ent(i)])
        return {'n': 1, 'exact': same(p.lf, it['lf']), 'intent': p.lf.intent == it['lf']['intent']}
    if kind in ('kag', 'kagCF'):                         # an answer plan -> sentence, checked against the plan
        prompt = tok.encode_marked(it['prompt'])
        if len(prompt) > eng.max_len - 24:
            return {}
        gen = eng.model.generate(prompt, S['<eos>'], max_new=min(110, eng.max_len - len(prompt)), mask=eng.mask_for(prompt))
        variants = [tok.encode_marked(v) for v in it['variants']]
        status = 'match' if gen in variants else 'paraphrase' if eng.signature(gen) in [eng.signature(v) for v in variants] else 'rejected'
        return {'n': 1, status: 1, 'example': (tok.decode(gen), eng.real.plain(it['variants'][0])) if status == 'rejected' else None}
    if kind == 'rag':                                    # a question about a known passage -> the answering sentence
        res, q = {}, eng.real.plain(it['q'])
        body = it['ptext'][it['ptext'].index(': ') + 2:] if it['pid'].startswith('card:') else it['ptext']
        sents = split_sents(body)
        prompt = [S['<rag>']] + tok.encode(it['ptext']) + [S['<q>']] + tok.encode_marked(it['q'], True)[:32] + [S['<a>']]
        if len(prompt) < eng.max_len - 2:
            res = {'n': 1, 'picked': sents[eng.pick_sentence(sents, q, prompt)[0]] == it['a'],
                   'model': sents[eng.choose_sentence(prompt, sents)[0]] == it['a']}
        hits = [h.rec.id for h in eng.retrieve(q, eng.link(q), 3)]
        return dict(res, r_n=1, top1=hits[:1] == [it['pid']], top3=it['pid'] in hits)
    if kind == 'natural':                                # a hand-written question, through the whole pipeline
        return natural_score(eng, it)

def total(results):
    out = {}
    for r in results:
        for k, v in r.items():
            if k in ('example', 'fail'):
                if v:
                    out.setdefault(k + 's', []).append(v)
            else:
                out[k] = out.get(k, 0) + int(v)
    return out


if __name__ == '__main__':
    final, reveal = '--final' in sys.argv, '--reveal' in sys.argv
    kw = {'wording': False, 'by_what': False} if '--before-step18' in sys.argv else {}
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    path = args[0] if args else os.path.join(OUT, 'model.json')
    with open(os.path.join(OUT, 'test.json'), encoding='utf-8') as f:
        test = json.load(f)
    with open(os.path.join(OUT, 'test_cf.json'), encoding='utf-8') as f:
        test_cf = json.load(f)
    sets = [('parse', 'parse', test['parse']), ('kag', 'kag', every(test['kag'], 450)), ('kagCF', 'kagCF', every(test_cf, 450)),
            ('rag', 'rag', test['rag']), ('natural_dev', 'natural', [t for t in NATURAL if t['split'] == 'dev'])]
    if final:
        sets.append(('natural_test', 'natural', [t for t in NATURAL if t['split'] == 'test']))
        sets.append(('natural2', 'natural', NATURAL2))
        sets.append(('natural4', 'natural', NATURAL4))
        sets.append(('natural5', 'natural', NATURAL5))
        sets.append(('natural6', 'natural', NATURAL6))
    t0, res = time.time(), {}
    with Pool(os.cpu_count() or 1, initializer=start_worker) as pool:
        for name, kind, items in sets:
            res[name] = total(pool.map(one, [(kind, it, path, kw) for it in items], 4))
            print('  ... %s done (%.0f s)' % (name, time.time() - t0), flush=True)
    p, k, c, g, nd = res['parse'], res['kag'], res['kagCF'], res['rag'], res['natural_dev']
    ok = lambda r: r.get('match', 0) + r.get('paraphrase', 0)
    print('\nreading questions (held-out, from the grammar):  %d of %d logical forms exact, intent right in %d' % (p['exact'], p['n'], p['intent']))
    print('wording answer plans (held-out plans):           %d of %d pass the check (%d word for word, %d reworded)' % (ok(k), k['n'], k.get('match', 0), k.get('paraphrase', 0)))
    print('wording plans with altered facts:                %d of %d pass the check' % (ok(c), c['n']))
    print('picking the answering sentence of a passage:     %d of %d by word overlap (the rule the engine uses); the model alone %d' % (g['picked'], g['n'], g['model']))
    print('finding the passage of a question:               first hit %d of %d, in the first three %d' % (g['top1'], g['r_n'], g['top3']))
    for name in ('natural_dev', 'natural_test'):
        if name in res:
            r = res[name]
            print('hand-written questions, %s half:  read correctly %d of %d, right answer route %d%s'
                  % ('development' if name == 'natural_dev' else 'held-back  ', r['parse'], r['n'], r['route'],
                     ', both lists or directions %d' % r['both'] if r.get('both') else ''))
            for f in r.get('fails', []):
                print('      ' + f)
    if 'natural2' in res:
        r = res['natural2']
        print('hand-written questions, natural2.py:        read correctly %d of %d, right answer route %d%s'
              % (r['parse'], r['n'], r['route'], ', both lists or directions %d' % r['both'] if r.get('both') else ''))
        for f in r.get('fails', []):
            print('      ' + f)
    if 'natural4' in res:
        r = res['natural4']
        print('hand-written questions, natural4.py:        read correctly %d of %d, right answer route %d%s'
              % (r['parse'], r['n'], r['route'], ', both lists or directions %d' % r['both'] if r.get('both') else ''))
        for f in r.get('fails', []):
            print('      ' + f)
    if 'natural5' in res:
        r = res['natural5']
        print('hand-written questions, natural5.py:        read correctly %d of %d, right answer route %d%s'
              % (r['parse'], r['n'], r['route'], ', both lists or directions %d' % r['both'] if r.get('both') else ''))
        for f in r.get('fails', []):
            print('      ' + f)
    if 'natural6' in res:
        r = res['natural6']
        print('new test questions (natural6.py):           read correctly %d of %d, right answer route %d%s'
              % (r['parse'], r['n'], r['route'], ', both lists or directions %d' % r['both'] if r.get('both') else ''))
        if reveal:
            for f in r.get('fails', []):
                print('      ' + f)
        else:
            r.pop('fails', None)                         # which ones stay hidden, also in out/eval.json
            print('      (which ones stay hidden; python evaluation/evaluate.py --final --reveal shows them, once, at the very end)')
    for a, b in (k.get('examples') or [])[:2]:
        print('a rejected sentence: %s\n         the plan says: %s' % (a, b))
    with open(os.path.join(OUT, 'eval.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print('\n(%.0f s; the numbers are saved in out/eval.json)' % (time.time() - t0))
