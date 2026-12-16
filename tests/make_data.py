"""Writes the stored results of the regression tests (tests/data/) from the current code, and says what changed.

Run it only when a change is meant to alter answers, signs or scores, then read the diff of tests/data/ before you
commit it:  python tests/make_data.py
The 50 questions themselves stay as they are in tests/data/answers.json; only their answers are written again.
"""
import os
from itertools import zip_longest

import golden
from tormer.engine import Engine


def previous(name, empty):
    return golden.load(name) if os.path.exists(os.path.join(golden.DATA, name)) else empty


def main():
    eng = Engine.load()
    if eng.model is None:
        raise SystemExit('There is no trained model in out/model.json.')

    old, new = previous('signs.json', {'rows': {}}), golden.sign_table(eng.G)
    changed = sum(a != b for x in new['rows'] for a, b in zip_longest(old['rows'].get(x, ''), new['rows'][x]))
    golden.save('signs.json', new)
    print('signs.json    %d of %d routes changed sign or appeared' % (changed, len(new['entities']) ** 2))

    items = golden.load('answers.json')
    changed = 0
    for it in items:
        lines = golden.report_lines(eng, it['q'])
        changed += lines != it['report']
        it['report'] = lines
    golden.save('answers.json', items)
    print('answers.json  %d of %d answers changed' % (changed, len(items)))

    old, new = previous('model.json', {}), golden.model_scores(eng.model, eng)
    golden.save('model.json', new)
    print('model.json    %s' % ('unchanged' if old == new else 'changed'))


if __name__ == '__main__':
    main()
