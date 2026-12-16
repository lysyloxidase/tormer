"""The benchmark's scorer (bench/score.py): how it finds facts, signs and abstentions, and that the questions are frozen."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
import score  # noqa: E402


@pytest.fixture(scope='module')
def m():
    return score.Matcher()


def fact(groups, sign=None):
    return {'all': [[a.strip() for a in g.split('|')] for g in groups.split(';')], 'sign': sign}


def test_entities_are_found_by_any_of_their_names(m):
    assert m.holds(fact('@S6K1'), 'mTORC1 phosphorylates p70S6K.')
    assert not m.holds(fact('@S6K1'), 'mTORC1 phosphorylates 4E-BP1.')


def test_a_fact_must_sit_in_one_sentence(m):
    assert m.holds(fact('@AMPK; @mTORC1'), 'AMPK inhibits mTORC1.')
    assert not m.holds(fact('@AMPK; @mTORC1'), 'AMPK is a kinase. mTORC1 is a complex.')


@pytest.mark.parametrize('text, sign', [
    ('AMPK inhibits mTORC1.', -1), ('Insulin activates Akt, which inhibits the TSC complex.', -1),
    ('A lack of leucine decreases the activity of mTORC1.', 1), ('Loss of TSC2 increases the activity of mTORC1.', -1),
    ('mTORC1 and Raptor.', None),
])
def test_sign_of_a_sentence(text, sign):
    assert score.sentence_sign(text) == sign


def test_a_relation_read_backwards_does_not_count_unless_passive(m):
    f = fact('@leucine; @mTORC1', 1)
    assert m.holds(f, 'Leucine activates mTORC1.')
    assert m.holds(f, 'mTORC1 is activated by leucine.')
    assert not m.holds(f, 'mTORC1 increases the uptake of leucine.')


def test_abstention_and_yes_no():
    assert score.abstains('The knowledge graph contains no regulatory route from X to Y.')
    assert score.abstains('This system only answers questions about the mTOR pathway.')
    assert not score.abstains('Rapamycin inhibits mTORC1.')
    assert score.yes_no('Yes. AMPK inhibits mTORC1.') is True and score.yes_no('AMPK inhibits mTORC1.') is None


def test_questions_are_frozen():
    items = score.load()
    assert len(items) == 160 and sum(it['part'] == 'dev' for it in items) == 54
