"""The symbolic reader (roadmap 1.2): it reads the questions of the grammar as the generator labels them, and the engine's
switch picks the reader (docs/adr/008-symbolic-reader.md)."""
import pytest

from tormer.knowledge.base import KB, Rng
from tormer.language import grammar as QG
from tormer.language import reader as RD
from tormer.language.reader import SymbolicReader, unmarked
from tormer.training import datagen as D


@pytest.fixture(scope='module')
def rd():
    return SymbolicReader()


def generated(n, seed):
    """n questions of every intent and some in the passive, as datagen.py makes them, with its labels."""
    gen, plain, intents = Rng(seed), Rng(seed + 1), list(D.PARSE_N)
    out = [D.with_rng(gen, plain, D.parse_example, intents[i % len(intents)]) for i in range(n)]
    return out + [D.with_rng(gen, plain, f) for _ in range(n // 20) for f in (D.passive_example, D.passive_extra_example)]


def known_ambiguity(found):
    """The only places where the generator gives the same words two logical forms: "is there a drug for <disease>"
    (drugs for it, or the disease's record), and a state named alone as the cause (an effect, or raising the state)."""
    frames = {f for _, fs in found for f in fs}
    return frames <= {'is there a drug for {X}', 'is there a drug for {Y}'} or any('{NP}' in f or '{CL}' in f for f in frames)


def test_the_copies_agree_with_the_generator():
    assert set(RD.NOUNS) == {w.strip() for w in D.NOUNS}
    assert set(RD.MODS) == {w.strip() for ws in D.MODS.values() for w in ws}
    assert RD.OPEN_PASSIVE == D.OPEN_PASSIVE
    assert RD.frame_words() == D.frame_words
    assert RD.content_words(KB, D.lex) == set(D.CONTENT)


def test_every_clean_question_of_the_grammar_is_read_as_the_generator_labels_it(rd, monkeypatch):
    monkeypatch.setattr(D, 'typo', lambda w: w)              # no typos, and a filler word instead of a stray word
    monkeypatch.setattr(QG, 'GENERAL', ['really'])
    for q, lf in generated(1500, 11):
        found = rd.read(*unmarked(q))
        assert found, 'not read: ' + q
        if len(found) > 1:
            assert known_ambiguity(found), '%s -> %s' % (q, found)
        else:
            assert dict(found[0][0]) == lf, '%s -> %s, not %s' % (q, dict(found[0][0]), lf)


def test_with_typos_and_stray_words_a_question_is_read_right_or_not_at_all(rd):
    items = generated(1500, 12)
    read = 0
    for q, lf in items:
        found = rd.read(*unmarked(q))
        if len(found) == 1:
            assert dict(found[0][0]) == lf, q
            read += 1
    assert read > 0.85 * len(items)


@pytest.mark.parametrize('q, lf', [
    ('How does AMPK inhibit mTORC1?', {'intent': 'EFFECT', 'x': 'AMPK', 'y': 'mTORC1'}),
    ('What happens to autophagy when mTORC1 is inhibited?', {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': -1, 'y': 'autophagy'}),
    ('Does Akt inhibit the TSC complex?', {'intent': 'YESNO', 'x': 'Akt', 'claim': -1, 'y': 'TSC'}),
    ('What activates mTORC2?', {'intent': 'IN', 'y': 'mTORC2', 'filter': 1}),
    # the engine matches "regulator" to Ragulator and "acting" to actin only approximately: the grammar's own words
    ('Is AMPK a regulator of mTORC1?', {'intent': 'YESNO', 'x': 'AMPK', 'claim': 0, 'y': 'mTORC1'}),
    ('Does Akt activate mTORC1 by acting on the TSC complex?', {'intent': 'YESNO', 'x': 'Akt', 'claim': 1, 'y': 'mTORC1'}),
])
def test_questions_typed_by_hand(eng, rd, q, lf):
    found = rd.read(q, [(m.pos, m.len, m.id, m.fuzzy) for m in eng.link(q)])
    assert [dict(f) for f, _ in found] == [lf]


def test_the_switch_picks_the_reader(eng):
    with pytest.raises(ValueError):
        type(eng)(eng.model, reader='grammar')
    inside, outside = 'How does AMPK inhibit mTORC1?', 'What role does Rheb play in mTORC1 activation?'
    try:
        for reader, by_inside, by_outside in (('model', 'model', 'model'), ('symbolic', 'grammar', 'nobody'),
                                              ('both', 'grammar', 'model')):
            eng.reader = reader
            for q, by in ((inside, by_inside), (outside, by_outside)):
                ments = eng.link(q)
                r = eng.read(q, ments, eng.encode_question(q, ments))
                assert r.by == by, (reader, q)
                if by == 'nobody':
                    assert r.lf.intent == 'TEXT'
        eng.reader = 'symbolic'
        assert any(n.startswith('No frame of the grammar fits') for n in eng.answer(outside).notes)
    finally:
        eng.reader = 'model'
