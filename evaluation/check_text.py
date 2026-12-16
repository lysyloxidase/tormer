"""TORmer, step 17: questions for the text, and the passive with phrases outside the verb lists.

Families of questions built from pairs X -> Y of the graph (up to 40 each); for each, how many readings are right.
  - why-questions with a perturbation or a negation in them: in the training data every question with "why" is a
    question for the text, but the model does not always see it in a long one, and differently in every run. The
    engine therefore answers every why-question from the text (the last column);
  - the passive with phrases that are in no verb list ("removed", "kept in check"): these the generator now teaches;
  - questions that must keep their reading;
  - what step 17 does not fix: questions for the text without "why", whose skeleton is a question for the graph
    ("mice lacking X" is a perturbation) while the generator dresses graph questions with such context on purpose.
    ("By what is Y activated?" is handled in step 18: python evaluation/check_wording.py.)

Run:  python evaluation/check_text.py
"""
from collections import Counter

from evaluate import same
from tormer.engine import Engine

N = 40


def main():
    eng = Engine.load()
    G = eng.G
    lab = lambda i: G.nodes[i].l

    def pairs(sign=None):
        out = []
        for e in G.edges:
            if e.s != e.o and 'compartment' not in (G.nodes[e.s].t, G.nodes[e.o].t) and \
                    (e.sign in (1, -1) if sign is None else e.sign == sign):
                out.append((e.s, e.o))
        return list(dict.fromkeys(out))[:N]

    p_any, p_pos, p_neg = pairs(), pairs(1), pairs(-1)
    third = [(a, b, p_any[(k + 7) % len(p_any)][0]) for k, (a, b) in enumerate(p_any)]
    third = [(a, b, c) for a, b, c in third if c not in (a, b)]
    singles = [(a,) for a in dict.fromkeys([a for a, _ in p_any] + [b for _, b in p_any])][:N]
    text = lambda *a: {'intent': 'TEXT'}
    families = [
        ('why-questions (always answered from the text)', None, None, None),
        ('Why do cells lacking X respond poorly to Y?', p_any, lambda a, b: 'Why do cells lacking %s respond poorly to %s?' % (lab(a), lab(b)), text),
        ('Why can X not switch Y off in cells lacking Z?', third, lambda a, b, c: 'Why can %s not switch %s off in cells lacking %s?' % (lab(a), lab(b), lab(c)), text),
        ('Why does X let go of Y when Z is around?', third, lambda a, b, c: 'Why does %s let go of %s when %s is around?' % (lab(a), lab(b), lab(c)), text),
        ('Why is the inhibition of Y by X important?', p_neg, lambda a, b: 'Why is the inhibition of %s by %s important?' % (lab(b), lab(a)), text),
        ('the passive with phrases that are in no verb list', None, None, None),
        ('How is Y removed by X?', p_any, lambda a, b: 'How is %s removed by %s?' % (lab(b), lab(a)), lambda a, b: {'intent': 'EFFECT', 'x': a, 'y': b}),
        ('How is Y kept in check by X?', p_any, lambda a, b: 'How is %s kept in check by %s?' % (lab(b), lab(a)), lambda a, b: {'intent': 'EFFECT', 'x': a, 'y': b}),
        ('How is Y toned down by X?  (in no list either)', p_any, lambda a, b: 'How is %s toned down by %s?' % (lab(b), lab(a)), lambda a, b: {'intent': 'EFFECT', 'x': a, 'y': b}),
        ('questions that must keep their reading', None, None, None),
        ('What happens to Y in cells lacking X?', p_any, lambda a, b: 'What happens to %s in cells lacking %s?' % (lab(b), lab(a)), lambda a, b: {'intent': 'PERTURB', 'x': a, 'dir': -1, 'y': b}),
        ('What is Y activated by?', p_pos, lambda a, b: 'What is %s activated by?' % lab(b), lambda a, b: {'intent': 'IN', 'y': b, 'filter': 1}),
        ('What is activated by X?', p_pos, lambda a, b: 'What is activated by %s?' % lab(a), lambda a, b: {'intent': 'OUT', 'x': a, 'filter': 1}),
        ('How does X activate Y?', p_pos, lambda a, b: 'How does %s activate %s?' % (lab(a), lab(b)), lambda a, b: {'intent': 'EFFECT', 'x': a, 'y': b}),
        ('not fixed', None, None, None),
        ('What happened to mice lacking X on a fatty diet?', singles, lambda a: 'What happened to mice lacking %s on a fatty diet?' % lab(a), text),
        ('Which functions of Y does X fail to block?', p_neg, lambda a, b: 'Which functions of %s does %s fail to block?' % (lab(b), lab(a)), text),
    ]
    print('%-52s %13s   %s' % ('', 'reading right', 'other readings'))
    for name, inst, make_q, make_gold in families:
        if inst is None:
            print('\n' + name + ':')
            continue
        c, from_text, qs = Counter(), 0, list({make_q(*a): a for a in reversed(inst)}.items())[::-1]
        for q, a in qs:
            ments = eng.link(q)
            lf = eng.parse(eng.encode_question(q, ments), ments).lf
            gold = make_gold(*a)
            ok = lf.intent == 'TEXT' if gold['intent'] == 'TEXT' else same(gold, lf)
            c['right' if ok else eng.lf_text(lf).split('(')[0]] += 1
            if name.startswith('Why'):
                from_text += eng.answer(q).mode == 'RAG'
        others = ', '.join('%s %d' % kv for kv in c.most_common() if kv[0] != 'right')
        extra = ('   answered from the text %d/%d' % (from_text, len(qs))) if name.startswith('Why') else ''
        print('  %-50s %6d/%-6d %s%s' % (name, c['right'], len(qs), others[:40], extra))


if __name__ == '__main__':
    main()
