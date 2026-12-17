"""The switches that turn a part of the engine off, for the ablations of roadmap 1.3 (docs/adr/009-ablations.md)."""
import pytest

from tormer.engine import Check, Engine

GRAPH_Q, TEXT_Q = 'How does AMPK inhibit mTORC1?', 'Why is mTORC1 found on lysosomes?'


@pytest.fixture
def switch(eng):
    """Sets switches of the shared engine for one test and puts them back afterwards."""
    saved = {k: getattr(eng, k) for k in ('check', 'graph', 'text')}

    def set_(**kw):
        for k, v in kw.items():
            setattr(eng, k, v)
    yield set_
    set_(**saved)


def test_everything_is_on_by_default(eng):
    assert (eng.check, eng.graph, eng.text) == (True, True, True)
    assert eng.answer(GRAPH_Q).mode == 'KAG' and eng.answer(TEXT_Q).mode == 'RAG'


def test_without_the_graph_a_graph_question_is_answered_from_the_text(eng, switch):
    switch(graph=False)
    r = eng.answer(GRAPH_Q)
    assert r.mode == 'RAG' and any('knowledge graph are switched off' in n for n in r.notes)


def test_without_the_text_only_the_graph_answers(eng, switch):
    switch(text=False)
    r = eng.answer(TEXT_Q)
    assert r.mode == 'NONE' and 'switched off' in r.text
    assert eng.answer(GRAPH_Q).mode == 'KAG'


def test_without_the_plan_check_the_models_sentence_is_shown(eng, switch, monkeypatch):
    planner = 'The planner wrote this sentence.'
    monkeypatch.setattr(Engine, 'verify_kag', lambda self, gen, plan: Check(ok=False, status='rejected', detail='', ref=planner))
    assert eng.answer(GRAPH_Q).body == planner
    switch(check=False)
    r = eng.answer(GRAPH_Q)
    assert r.body == r.raw != planner and any('check is switched off' in n for n in r.notes)
