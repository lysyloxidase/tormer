"""Entity linking and the tokenizer."""
from tormer.knowledge.base import KB
from tormer.reasoning.solver import LogicalForm

QUESTION = "Does Rapamycin block mTORC1's phosphorylation of p70S6K at Thr389?"


def test_linking_finds_entities_synonyms_and_sites(eng):
    segs = [(kind, v) for kind, v, _, _ in eng.lex.segment(QUESTION, True) if kind != 'word']
    assert segs == [('ent', 'rapamycin'), ('ent', 'mTORC1'), ('ent', 'S6K1'), ('site', 'Thr389'), ('punct', '?')]


def test_approximate_match(eng):
    ments = eng.link('What does rapamycn do?')
    assert [(m.id, m.fuzzy, m.surface) for m in ments] == [('rapamycin', True, 'rapamycn')]


def test_round_trip_of_every_passage(eng):
    bad = [c.id for c in KB.chunks if eng.tok.decode(eng.tok.encode(c.t)) != c.t]
    assert not bad, 'these passages do not come back unchanged: ' + ', '.join(bad)


def test_a_question_comes_back_with_canonical_names(eng):
    assert eng.tok.decode(eng.tok.encode(QUESTION, True)) == 'Does Rapamycin block mTORC1 phosphorylation of S6K1 at Thr389?'


def test_marked_tokens(eng):
    """A logical form, written by the realizer, becomes one token per element."""
    s = eng.real.lf(LogicalForm(intent='EFFECT', x='insulin', y='S6K1'))
    assert [eng.tok.vocab[i] for i in eng.tok.encode_marked(s)] == ['I:EFFECT', 'E:insulin', 'E:S6K1']


def test_entity_tokens(eng):
    tok = eng.tok
    for e in KB.entities:
        i = tok.id['E:' + e.id]
        assert tok.is_ent(i) and tok.ent_id(i) == e.id
