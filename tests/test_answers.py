"""The full answers to 50 fixed questions, against tests/data/answers.json.

The questions come from the development sets (natural.py to natural6.py) and cover every intent, every mode and every
rule note. The stored answers are what the engine said when they were written, right or wrong: the test notices any
change, it does not judge correctness (evaluation/ does that).
"""
import difflib
import re

import pytest

import golden

ITEMS = golden.load('answers.json')


@pytest.mark.parametrize('item', ITEMS, ids=[it['from'] for it in ITEMS])
def test_answer_is_unchanged(eng, item):
    have = golden.report_lines(eng, item['q'])
    assert have == item['report'], '\n' + '\n'.join(difflib.unified_diff(item['report'], have, 'stored', 'now', lineterm=''))


def test_the_questions_cover_every_intent_and_mode():
    lines = [line for it in ITEMS for line in it['report']]
    intents = {m.group(1) for line in lines for m in [re.search(r'sure; ([A-Z]+) ', line)] if m}
    modes = {line.split(None, 1)[1] for line in lines if line.startswith('mode:')}
    assert len(ITEMS) == 50 and len(intents) == 15
    assert modes == {'knowledge graph', 'text passages', 'entity card', 'out of scope'}
