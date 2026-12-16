"""TORmer, an extra check: does the model read the sign and the direction of a question?

"What activates mTORC1?" and "What inhibits mTORC1?" differ in one word, and so do "What happens if mTORC1 is
activated?" and "What happens if mTORC1 is inhibited?". When the model reads such a question, it writes the intent
and the entity, and then has to choose: the sign <+> (activators) or <-> (inhibitors), or no sign, which gives both
lists; or the direction <up> or <down>. The engine reports only how sure the model was of the intent. This script
asks such pairs of questions about every entity for which the graph has an answer both ways, and counts how often
the choice comes out right and how sure the model was of it.

Run:  python evaluation/check_signs.py
"""
from math import exp

from tormer.engine import Engine
from tormer.knowledge.base import Obj
from tormer.reasoning.solver import is_empty

NAMES = {'<+>': 'activators', '<->': 'inhibitors', '<up>': 'up', '<down>': 'down'}
GUESS = 0.7                      # a choice made with a lower probability than this counts as a guess
SHOWN = 12                       # backwards readings listed at most per kind of question
KINDS = [   # intent, where the entity sits, the field and its two values, the question, and a title
    ('IN', 'y', 'filter', (1, -1), lambda e, f: 'What %s %s?' % ('activates' if f > 0 else 'inhibits', e.l),
     '"What activates Y?" and "What inhibits Y?", for every Y with both activators and inhibitors'),
    ('OUT', 'x', 'filter', (1, -1), lambda e, f: 'What does %s %s?' % (e.l, 'activate' if f > 0 else 'inhibit'),
     '"What does X activate?" and "What does X inhibit?", for every X that both activates and inhibits something'),
    ('PERTURB', 'x', 'dir', (1, -1), lambda e, d: 'What happens if %s %s %s?' % (e.l, 'are' if e.pl else 'is', 'activated' if d > 0 else 'inhibited'),
     '"What happens if X is activated?" and "What happens if X is inhibited?", for every X with effects both ways')]


def choice_reading(eng, q, choices):
    """The logical form of a question, and the probability of each of the given tokens at the point where the model
    chose one of them (None when it chose none). The probabilities are taken over the whole vocabulary, like the
    percentage the engine prints for the intent."""
    S = eng.S
    ments = eng.link(q)
    q_ids = eng.encode_question(q, ments)
    p = eng.parse(q_ids, ments)
    st, scores = eng.model.read([S['<parse>']] + q_ids[:eng.max_len - 12] + [S['<lf>']])
    for t in p.out:                                      # go through the tokens the model chose, one by one
        if eng.tok.vocab[t] in choices:
            mx = max(scores)
            z = sum(exp(v - mx) for v in scores)
            return p.lf, {k: exp(scores[S[k]] - mx) / z for k in choices}, eng.tok.vocab[t]
        scores = eng.model.step(t, st)
    return p.lf, None, None


def main():
    eng = Engine.load()
    if not eng.model:
        raise SystemExit('There is no trained model in out/model.json.')
    for intent, role, field, values, ask, title in KINDS:
        choices = ('<up>', '<down>') if intent == 'PERTURB' else ('<+>', '<->')
        token = dict(zip(values, choices))               # the token that each value is written as
        nodes = [n for n in eng.G.nodes.values()
                 if all(not is_empty(eng.solver.solve(Obj(intent=intent, **{role: n.id, field: v}))) for v in values)]
        n = {'right': 0, 'backwards': 0, 'none': 0, 'other': 0, 'right_guess': 0, 'backwards_guess': 0}
        backwards = []
        for node in nodes:
            for v in values:
                q = ask(node, v)
                lf, probs, chosen = choice_reading(eng, q, choices)
                if lf.intent != intent or lf.get(role) != node.id or lf.get('type'):
                    n['other'] += 1                      # read as a different question
                elif chosen is None:
                    n['none'] += 1                       # no sign: the answer lists activators and inhibitors
                else:
                    verdict = 'right' if chosen == token[v] else 'backwards'
                    n[verdict] += 1
                    n[verdict + '_guess'] += probs[chosen] < GUESS
                    if verdict == 'backwards':
                        other = [c for c in choices if c != chosen][0]
                        backwards.append('   %-48s -> %-36s %s %d%%, %s %d%%' % (q, eng.lf_text(lf), NAMES[chosen],
                                         round(100 * probs[chosen]), NAMES[other], round(100 * probs[other])))
        what = 'direction' if intent == 'PERTURB' else 'sign'
        print('%s: %d questions' % (title, 2 * len(nodes)))
        print('   %s right %d   backwards %d   %sread as another question %d' % (
            what, n['right'], n['backwards'], '' if intent == 'PERTURB' else 'no sign, so both lists %d   ' % n['none'], n['other']))
        line = '   the %s was a guess (below %d%%) in %d of the %d right readings' % (what, 100 * GUESS, n['right_guess'], n['right'])
        if n['backwards']:
            line += ' and in %d of the %d backwards ones' % (n['backwards_guess'], n['backwards'])
        print(line)
        if backwards:
            print('   read backwards:')
            print('\n'.join(backwards[:SHOWN]))
            if len(backwards) > SHOWN:
                print('   ... and %d more' % (len(backwards) - SHOWN))
        print()


if __name__ == '__main__':
    main()
