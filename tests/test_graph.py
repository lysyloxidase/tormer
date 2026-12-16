"""The knowledge graph: routes between entities and their net signs."""
import pytest

import golden
from tormer.graph.graph import arrow, signed

# Textbook relations of the mTOR pathway that the graph must reproduce: (from, to, net sign of the main route).
KNOWN = [
    ('insulin', 'mTORC1', 1), ('amino_acids', 'mTORC1', 1), ('Rheb', 'mTORC1', 1), ('AMPK', 'mTORC1', -1),
    ('TSC2', 'mTORC1', -1), ('rapamycin', 'mTORC1', -1), ('Torin1', 'mTORC1', -1), ('LKB1', 'AMPK', 1),
    ('PI3K', 'Akt', 1), ('PTEN', 'Akt', -1), ('mTORC2', 'Akt', 1), ('Akt', 'TSC', -1),
    ('mTORC1', 'S6K1', 1), ('mTORC1', '4EBP1', -1), ('mTORC1', 'ULK1', -1), ('mTORC1', 'TFEB', -1),
    ('mTORC1', 'autophagy', -1), ('mTORC1', 'protein_synthesis', 1), ('mTORC1', 'lysosome_biogenesis', -1),
    ('TFEB', 'lysosome_biogenesis', 1), ('insulin', 'autophagy', -1), ('AMPK', 'autophagy', 1),
    ('rapamycin', 'autophagy', 1), ('S6K1', 'IRS1', -1),
]


@pytest.mark.parametrize('x, y, sign', KNOWN)
def test_known_relations(graph, x, y, sign):
    r = graph.routes(x, y)
    assert r is not None, '%s -> %s: no route' % (x, y)
    assert r.main.sign == sign, '%s -> %s: %s' % (x, y, arrow(r.main.edges, graph.nodes))


def test_sign_of_a_route_is_the_product_of_its_steps(graph):
    """A signed edge contributes its sign, the step from a component to its complex counts as +1."""
    checked = 0
    for x in graph.nodes:
        for y in graph.nodes:
            r = graph.routes(x, y)
            for route in (r.main, r.opp) if r else ():
                if route is None:
                    continue
                product = 1
                for e in route.edges:
                    product *= e.sign if signed(e) else 1
                assert product == route.sign, '%s -> %s: %s' % (x, y, arrow(route.edges, graph.nodes))
                checked += 1
    assert checked > 1000


def test_routes_are_connected_and_start_and_end_right(graph):
    for x, y, _ in KNOWN:
        edges = graph.routes(x, y).main.edges
        assert edges[0].s == x
        assert all(a.o == b.s for a, b in zip(edges, edges[1:]))
        lifted = edges[-1].o != y                      # a component's route may end at its complex
        assert not lifted or y in {e.s for e in graph.edges if e.kind == 'part' and e.o == edges[-1].o}


def test_feedback_route_is_marked(graph):
    """S6K1 inhibits IRS1: a feedback loop of mTORC1 signalling, class 2."""
    main = graph.routes('S6K1', 'IRS1').main
    assert main.fb and main.cls == 2


def test_every_net_sign_is_as_stored(graph):
    """The net sign of the main route between every two entities, against tests/data/signs.json. A sign flipped in
    kb.py changes at least the route of that edge itself, since a direct signed edge is always the main route."""
    want, have = golden.load('signs.json'), golden.sign_table(graph)
    assert have['entities'] == want['entities'], 'the entities changed; see tests/make_data.py'
    ids = have['entities']
    diff = ['%s -> %s: %s became %s' % (x, y, a, b) for x in ids
            for y, a, b in zip(ids, want['rows'][x], have['rows'][x]) if a != b]
    assert not diff, '%d routes changed:\n  ' % len(diff) + '\n  '.join(diff[:25])
