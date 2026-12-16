"""The solver: answer plans for fixed logical forms."""
from tormer.reasoning.solver import LogicalForm, is_empty


def plan(solver, **lf):
    return solver.solve(LogicalForm(**lf))


def chain(p):
    return [(e.s, e.o, e.sign) for e in p.facts]


def test_effect_through_a_route(solver):
    p = plan(solver, intent='EFFECT', x='insulin', y='S6K1')
    assert (p.res.kind, p.res.sign) == ('indirect', 1)
    assert chain(p) == [('insulin', 'Akt', 1), ('Akt', 'TSC', -1), ('TSC', 'Rheb', -1), ('Rheb', 'mTORC1', 1),
                        ('mTORC1', 'S6K1', 1)]
    assert p.facts[-1].site == 'Thr389'


def test_effect_read_the_other_way_round(solver):
    """Autophagy does not act on insulin, but insulin acts on autophagy: the plan says so (swapped)."""
    p = plan(solver, intent='EFFECT', x='autophagy', y='insulin')
    assert p.swapped and (p.x, p.y) == ('insulin', 'autophagy')
    assert (p.res.kind, p.res.sign) == ('indirect', -1)


def test_yes_no(solver):
    assert plan(solver, intent='YESNO', x='AMPK', y='mTORC1', claim=1).yes == 0      # does AMPK activate mTORC1? no
    assert plan(solver, intent='YESNO', x='AMPK', y='mTORC1', claim=-1).yes == 1     # does it inhibit it? yes


def test_perturbation_with_a_read_out(solver):
    """More rapamycin, more autophagy: rapamycin -| mTORC1 -| ULK1 -> autophagy."""
    p = plan(solver, intent='PERTURB', x='rapamycin', dir=1, y='autophagy')
    assert (p.res.kind, p.res.sign) == ('indirect', 1)
    assert chain(p) == [('rapamycin', 'mTORC1', -1), ('mTORC1', 'ULK1', -1), ('ULK1', 'autophagy', 1)]


def test_perturbation_without_a_read_out(solver):
    p = plan(solver, intent='PERTURB', x='amino_acids', dir=-1)
    effects = {t.id: t.sign for t in p.effects}
    assert effects['autophagy'] == 1 and effects['protein_synthesis'] == -1 and effects['lysosome_biogenesis'] == 1
    assert len(p.paths) == len(p.effects)


def test_lists(solver):
    assert {e.s for e in plan(solver, intent='KINASES', y='Akt').facts} == {'PDK1', 'mTORC2'}
    assert {e.s for e in plan(solver, intent='IN', y='mTORC1', filter=-1, type='drug').facts} == \
        {'rapamycin', 'everolimus', 'temsirolimus', 'Torin1'}
    assert {e.s for e in plan(solver, intent='PARTS', x='mTORC1').facts} == {'mTOR', 'Raptor', 'mLST8', 'PRAS40', 'DEPTOR'}
    assert [e.o for e in plan(solver, intent='PARTOF', x='Raptor').facts] == ['mTORC1']
    assert [e.o for e in plan(solver, intent='WHERE', x='mTORC1').facts] == ['lysosome']
    assert {e.s for e in plan(solver, intent='DIS', x='tuberous_sclerosis').facts} >= {'TSC1', 'TSC2'}
    assert [(e.o, e.site) for e in plan(solver, intent='SITE', x='mTORC1', y='S6K1').facts] == [('S6K1', 'Thr389')]
    assert [e.o for e in plan(solver, intent='OUT', x='AMPK', filter=-1).facts] == ['mTORC1']


def test_empty_plan(solver):
    assert is_empty(plan(solver, intent='EFFECT', x='lifespan', y='glucose'))
    assert not is_empty(plan(solver, intent='EFFECT', x='insulin', y='S6K1'))


def test_every_logical_form_can_be_solved(solver):
    lfs = solver.enumerate()
    assert len(lfs) > 20000
    answered = sum(not is_empty(solver.solve(lf)) for lf in lfs if lf.intent != 'DEFINE')
    assert answered > 0.9 * len(lfs)
