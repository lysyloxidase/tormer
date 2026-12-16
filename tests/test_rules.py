"""The rules that the engine applies on top of the model, each on fixed questions and each switched off once, to show
what it changes: an unsure reading goes to the text, an unsure sign or direction gives both (fixes A and C after
step 12), "why" goes to the text (step 17), the wording and "by what" (step 18)."""
import pytest

from tormer.reasoning.rules import BY_WHAT, WHY, flat


def reading(eng, q):
    r = eng.answer(q)
    return eng.lf_text(r.lf or r.parse.lf), r


@pytest.mark.parametrize('q, asks_why', [
    ('Why does rapamycin activate Akt?', True), ('How come mTORC1 sits on the lysosome?', True),
    ('What does rapamycin do to Akt?', False), ('Which kinase phosphorylates ULK1 and why?', True),
    ('How does insulin act on mTORC1?', False),
])
def test_why_pattern(q, asks_why):
    assert bool(WHY.search(q)) == asks_why


@pytest.mark.parametrize('q, by_what', [
    ('By what is ULK1 phosphorylated?', True), ('By which proteins is mTORC2 activated?', True),
    ('By whom is the TSC complex inhibited?', True), ('What is ULK1 phosphorylated by?', False),
    ('How is mTORC1 activated by insulin?', False),
])
def test_by_what_pattern(q, by_what):
    assert bool(BY_WHAT.match(flat(q))) == by_what


def test_why_rule(eng, monkeypatch):
    """Step 17: a question that asks why is answered from the text, even when the model read a graph question."""
    q = 'Why do cells lacking the TSC complex respond poorly to insulin?'
    lf, r = reading(eng, q)
    assert (lf, r.mode) == ('look-up-in-text', 'RAG') and r.notes[0].startswith('A question that asks why')
    monkeypatch.setattr(eng, 'why_text', False)
    lf, r = reading(eng, q)
    assert (lf, r.mode) == ('perturb(TSC complex down)', 'KAG')


def test_by_what_rule(eng, monkeypatch):
    """Step 18: "By what is X activated?" asks for the activators of X; the model alone read what X activates."""
    q = 'By what is AMPK activated?'
    lf, r = reading(eng, q)
    assert lf == 'activators-of(AMPK)' and r.notes[0].startswith('A question that starts with "by what"')
    monkeypatch.setattr(eng, 'by_what', False)
    assert reading(eng, q)[0] == 'activated-by(AMPK)'


@pytest.mark.parametrize('q, x, direction, phrase', [
    ('When AMPK is missing, what happens to mTORC1?', 'AMPK', -1, '{X} {is:X} missing'),
    ('What happens to mTORC1 when amino acids are scarce?', 'amino_acids', -1, '{X} {is:X} scarce'),
    ('What happens to S6K1 when rapamycin is withdrawn?', 'rapamycin', -1, '{X} {is:X} withdrawn'),
    ('How does Akt respond to PTEN deletion?', 'PTEN', -1, '{X} deletion'),
    ('What are the consequences of everolimus treatment for 4E-BP1?', 'everolimus', 1, '{X} treatment'),
    ('What happens to mTORC1 when leucine is abundant?', 'leucine', 1, '{X} {is:X} abundant'),
    ('What does AMPK do to mTORC1?', 'AMPK', None, None),
])
def test_direction_from_the_wording(eng, q, x, direction, phrase):
    found = eng.direction_words(q, eng.link(q), x)
    assert found == ({direction: phrase} if direction else {})


def test_wording_rule(eng, monkeypatch):
    """Step 18: the wording decides the direction. Without the rule the model reads "AMPK is missing" as more AMPK."""
    q = 'When AMPK is missing, what happens to mTORC1?'
    lf, r = reading(eng, q)
    assert lf == 'perturb(AMPK down, read out mTORC1)' and r.notes[0].startswith('The direction comes from the wording')
    monkeypatch.setattr(eng, 'wording', [])
    assert reading(eng, q)[0] == 'perturb(AMPK up, read out mTORC1)'


def test_both_lists_and_both_directions(eng, monkeypatch):
    """Fixes A and C: when the model is not sure of a sign or a direction, both lists or both directions are given.
    A threshold above 100% makes it never sure."""
    monkeypatch.setattr(eng, 'sign_sure', 1.01)
    r = eng.answer('What inhibits mTORC1?')
    assert r.broadened and r.lf.filter == 0 and 'so both were looked up' in r.notes[0]
    assert {e.sign for e in r.plan.facts} == {1, -1}
    r = eng.answer('How would extra Rheb change S6K1?')
    assert r.broadened and 'so both are described' in r.notes[0]
    p, twin = r.plan, r.plan.twin                       # lowering Rheb, and raising it: every effect turns round
    assert twin.dir == -p.dir and {t.id: -t.sign for t in p.effects} == {t.id: t.sign for t in twin.effects}


def test_uncertain_reading_goes_to_the_text(eng, monkeypatch):
    """A reading below min_conf is answered from the text. A threshold above 100% sends every graph reading there."""
    monkeypatch.setattr(eng, 'min_conf', 1.01)
    lf, r = reading(eng, 'What does AMPK do to mTORC1?')
    assert (lf, r.mode) == ('look-up-in-text', 'RAG') and r.notes[0].startswith('The reading of the question was uncertain')
