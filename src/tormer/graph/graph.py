"""TORmer, step 2: the knowledge graph. A directed graph with signed edges (+ activates, - inhibits),
a route search that knows about signs and feedback loops, the propagation of a perturbation,
and personalized PageRank.

Run:  python -m tormer.graph.graph
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from tormer.knowledge.base import KB, Entity

StateKey = tuple[str, int, int, int]                # (node, net sign, passed mTORC1?, class)

STRUCT = ('part', 'loc', 'treat', 'cause')
PEN = {3: 0, 2: 0.15, 1: 2.5}          # a weaker edge makes the route longer
COND_PEN, LIFT_COST, MAX_HOPS, FB_MAX_HOPS, OPP_MARGIN = 2.5, 1.3, 8, 6, 4
CORE = 'mTORC1'


@dataclass(slots=True)
class Edge:
    """A relation of the graph: kind 'reg' (a signed regulation, with mechanism) or a structural one (part, loc, treat,
    cause). i is its place in kb.EDGES; w its weight (3 canonical, 2 default, 1 weak); fb marks a feedback edge."""
    i: int
    s: str
    o: str
    w: int
    site: str | None
    note: str | None
    refs: list[str]
    cond: bool
    sum: bool
    fb: int
    kind: str
    sign: int
    mech: str | None


@dataclass(slots=True)
class SearchState:
    """A step of the route search: where it is, the net sign so far, whether it passed mTORC1, the class of the route
    (0 feed-forward, 1 through a conditional edge, 2 through a feedback edge), its cost and length, and how it got here."""
    node: str
    sign: int
    core: int
    cls: int
    cost: float
    hops: int
    prev: 'SearchState | None'
    via: Edge | None


@dataclass(slots=True)
class Route:
    """A route between two entities: its edges, net sign, cost, distance from the canonical route (pen), class, and
    whether it passes a conditional edge or a feedback loop."""
    edges: list[Edge]
    sign: int
    cost: float
    pen: float
    cls: int
    cond: bool
    fb: bool


@dataclass(slots=True)
class Routes:
    """The main route and, when the graph holds a comparable one of the opposite sign, that one too."""
    main: Route
    opp: Route | None


@dataclass(slots=True)
class Effect:
    """A consequence of a perturbation: the entity, the direction it goes, and the route that carries it with that
    route's cost and pen."""
    id: str
    sign: int
    cost: float
    pen: float
    route: Route


def signed(e: Edge) -> bool:
    return e.kind == 'reg' and e.sign != 0


class Graph:
    def __init__(self, kb: type[KB] = KB) -> None:
        self.nodes: dict[str, Entity] = {e.id: e for e in kb.entities}
        self.edges: list[Edge] = []
        self.out: dict[str, list[Edge]] = {i: [] for i in self.nodes}
        self.inn: dict[str, list[Edge]] = {i: [] for i in self.nodes}
        self.cache: dict[str, dict[str, dict[int, SearchState | None]]] = {}
        for i, (s, rel, o, op) in enumerate(kb.edges):
            if s not in self.nodes or o not in self.nodes:
                raise ValueError('unknown entity in relation: %s -> %s' % (s, o))
            if rel in STRUCT:
                kind, sign, mech = rel, 0, None
            else:
                kind, sign, mech = 'reg', {'+': 1, '-': -1}.get(rel[0], 0), rel[1:] or None
            e = Edge(i=i, s=s, o=o, w=op.get('w', 2), site=op.get('site'), note=op.get('note'), refs=op.get('refs', []),
                     cond=bool(op.get('cond')), sum=bool(op.get('sum')), fb=op.get('fb', 0), kind=kind, sign=sign, mech=mech)
            self.edges.append(e)
            self.out[s].append(e)
            self.inn[o].append(e)

    def out_e(self, node: str, f: Callable[[Edge], Any] | None = None) -> list[Edge]:
        return [e for e in self.out.get(node, []) if f is None or f(e)]

    def in_e(self, node: str, f: Callable[[Edge], Any] | None = None) -> list[Edge]:
        return [e for e in self.inn.get(node, []) if f is None or f(e)]

    def complexes_of(self, node: str) -> list[str]:
        return [e.o for e in self.out_e(node, lambda e: e.kind == 'part')]

    def parts_of(self, node: str) -> list[str]:
        return [e.s for e in self.in_e(node, lambda e: e.kind == 'part')]

    def steps(self, node: str) -> list[tuple[Edge, int, float]]:
        """Edges along which regulation travels: signed relations, plus the step from a component to its complex."""
        res: list[tuple[Edge, int, float]] = []
        for e in self.out[node]:
            if signed(e):
                res.append((e, e.sign, 1 + PEN[e.w] + (COND_PEN if e.cond else 0)))
            elif e.kind == 'part' and not any(signed(x) and x.o == e.o for x in self.out[node]):
                res.append((e, 1, LIFT_COST))
        return res

    def search(self, src: str) -> dict[str, dict[int, SearchState | None]]:
        """Route search from one source. A search state is (node, net sign, passed mTORC1?, class); the class of a route is
             0 feed-forward, 1 feed-forward but through a conditional edge, 2 through one feedback edge.
        An edge marked fb=1 always closes a feedback loop; fb=2 does so only when the route already passed mTORC1.
        Cheapest-first search over these states gives, for every node, the best activating and the best inhibiting
        route. Routes never visit a node twice. Returns {node: {+1: state or None, -1: state or None}}."""
        if src in self.cache:
            return self.cache[src]
        start = SearchState(node=src, sign=1, core=int(src == CORE), cls=0, cost=0, hops=0, prev=None, via=None)
        dist: dict[StateKey, SearchState] = {(src, 1, start.core, 0): start}
        done: set[StateKey] = set()

        def on_path(st: SearchState | None, node: str) -> bool:
            while st:
                if st.node == node:
                    return True
                st = st.prev
            return False

        while True:
            uk: StateKey | None = None
            best = float('inf')
            for k, v in dist.items():
                if k not in done and v.cost < best:
                    best, uk = v.cost, k
            if uk is None:
                break
            done.add(uk)
            u = dist[uk]
            if u.hops >= MAX_HOPS:
                continue
            for e, sign, cost in self.steps(u.node):
                nxt = e.o
                if on_path(u, nxt):
                    continue
                is_fb = e.fb == 1 or (e.fb == 2 and u.core == 1)
                if is_fb and u.cls == 2:                         # at most one feedback edge per route
                    continue
                cls = 2 if is_fb else max(u.cls, 1 if e.cond else 0)
                if cls == 2 and u.hops + 1 > FB_MAX_HOPS:        # feedback routes are kept short
                    continue
                nv = SearchState(node=nxt, sign=u.sign * sign, core=u.core or int(nxt == CORE), cls=cls, cost=u.cost + cost,
                                 hops=u.hops + 1, prev=u, via=e)
                k = (nxt, nv.sign, nv.core, cls)
                if k not in dist or nv.cost < dist[k].cost - 1e-9:
                    dist[k] = nv
                    done.discard(k)
        res: dict[str, dict[int, SearchState | None]] = {}    # per node and sign: the best state, preferring the lower class and then the lower cost
        for st in dist.values():
            if st.node == src:
                continue
            slot = res.setdefault(st.node, {1: None, -1: None})
            cur = slot[st.sign]
            if not cur or st.cls < cur.cls or (st.cls == cur.cls and st.cost < cur.cost):
                slot[st.sign] = st
        self.cache[src] = res
        return res

    def routes(self, src: str, dst: str) -> Routes | None:
        """The main route from src to dst and, when the graph also holds a comparable route of the opposite sign,
        that one too. "Comparable" means: at most one class worse than the main route and not much longer."""
        if src == dst:
            return None
        slot = self.search(src).get(dst) or {1: None, -1: None}

        def route(st: SearchState | None) -> Route | None:
            if not st:
                return None
            edges: list[Edge] = []
            s = st
            while s.prev:
                assert s.via is not None                         # every state after the first came through an edge
                edges.insert(0, s.via)
                s = s.prev
            pen: float = 0                                       # how far the route is from the canonical one
            for e in edges:
                if e.kind == 'reg':
                    pen += PEN[e.w] + (COND_PEN if e.cond else 0)
            return Route(edges=edges, sign=st.sign, cost=st.cost, pen=pen, cls=st.cls, cond=any(e.cond for e in edges),
                         fb=st.cls == 2)

        direct = sorted(self.out_e(src, lambda e: e.o == dst and signed(e)), key=lambda e: (e.cond, -e.w, e.i))
        main: Route | None
        if direct:                                               # a direct signed edge always is the main route
            d = direct[0]
            fb = d.fb == 1 or (d.fb == 2 and src == CORE)
            pen = PEN[d.w] + (COND_PEN if d.cond else 0)
            main = Route(edges=[d], sign=d.sign, cost=1 + pen, pen=pen, cls=2 if fb else 1 if d.cond else 0, cond=d.cond, fb=fb)
            opp = route(slot[-d.sign])
        else:
            a, b = slot[1], slot[-1]
            if not a and not b:
                return None
            a_better = not b or (a and (a.cls < b.cls or (a.cls == b.cls and a.cost <= b.cost)))
            main, opp = (route(a), route(b)) if a_better else (route(b), route(a))
        assert main is not None                                  # a_better picks the route that exists
        if opp and (opp.cls > main.cls + 1 or opp.cost > main.cost + OPP_MARGIN):
            opp = None
        return Routes(main=main, opp=opp)

    def path(self, src: str, dst: str) -> Route | None:
        r = self.routes(src, dst)
        return r.main if r else None

    def propagate(self, src: str, direction: int) -> list[Effect]:
        """Consequences of a perturbation: direction = +1 (more / activation) or -1 (less / inhibition).
        Only unambiguous feed-forward routes count: no conditional edges, no feedback, no comparable opposing route."""
        res: list[Effect] = []
        for node in self.search(src):
            r = self.routes(src, node)
            if not r or r.main.cls != 0 or (r.opp and r.opp.cls == 0):
                continue
            res.append(Effect(id=node, sign=direction * r.main.sign, cost=r.main.cost, pen=r.main.pen, route=r.main))
        res.sort(key=lambda t: (t.pen, t.cost))                  # canonical routes first, then short ones
        return res

    def lift_target(self, node: str) -> Edge | None:
        """If an entity has no regulators of its own but belongs to a complex that has some: the edge to that complex."""
        if self.in_e(node, signed):
            return None
        cs = [c for c in self.complexes_of(node) if self.in_e(c, signed)]
        return self.out_e(node, lambda e: e.kind == 'part' and e.o == cs[0])[0] if cs else None

    def ppr(self, seeds: Sequence[str], alpha: float = 0.3, iters: int = 25) -> dict[str, float]:
        """Personalized PageRank (power iteration) on the undirected graph: ranks nodes around the entities of a question."""
        ids = list(self.nodes)
        idx = {k: i for i, k in enumerate(ids)}
        adj: list[list[tuple[int, Any]]] = [[] for _ in ids]
        for e in self.edges:
            adj[idx[e.s]].append((idx[e.o], e.w))
            adj[idx[e.o]].append((idx[e.s], e.w))
        s = [0.0] * len(ids)
        for k in seeds:
            if k in idx:
                s[idx[k]] = 1 / len(seeds)
        p = s[:]
        for _ in range(iters):
            q = [0.0] * len(ids)
            for i, nb in enumerate(adj):
                if p[i] and nb:
                    tw = sum(w for _, w in nb)
                    for j, w in nb:
                        q[j] += (1 - alpha) * p[i] * w / tw
            p = [qi + alpha * si for qi, si in zip(q, s)]
        return dict(zip(ids, p))


def arrow(edges: Sequence[Edge], nodes: dict[str, Entity], marks: tuple[str, str, str] = (' -> ', ' -| ', ' -- ')) -> str:
    """A route in pathway notation: insulin -> Akt -| TSC complex -| Rheb -> mTORC1."""
    s = nodes[edges[0].s].l
    for e in edges:
        s += ' (in %s)' % nodes[e.o].l if e.kind == 'part' else marks[0 if e.sign > 0 else 1 if e.sign < 0 else 2] + nodes[e.o].l
    return s


if __name__ == '__main__':
    G = Graph()
    kinds: dict[str, int] = {}
    for e in G.edges:
        k = e.kind if e.kind != 'reg' else 'activation' if e.sign > 0 else 'inhibition' if e.sign < 0 else 'neutral'
        kinds[k] = kinds.get(k, 0) + 1
    print('graph: %d nodes, %d edges (%s), %d feedback edges' % (len(G.nodes), len(G.edges),
          ', '.join('%s %d' % kv for kv in kinds.items()), sum(1 for e in G.edges if e.fb)))
    word = {1: 'activates', -1: 'inhibits'}
    for x, y in (('insulin', 'mTORC1'), ('amino_acids', 'autophagy'), ('rapamycin', 'Akt')):
        r = G.routes(x, y)
        assert r is not None
        print('\n%s -> %s: net effect %s, cost %.2f%s' % (x, y, word[r.main.sign], r.main.cost, ', through a feedback loop' if r.main.fb else ''))
        print('   ' + arrow(r.main.edges, G.nodes))
        if r.opp:
            print('   opposing route (%s): %s' % (word[r.opp.sign], arrow(r.opp.edges, G.nodes)))
    down = G.propagate('amino_acids', -1)
    print('\nwhen amino acids are missing: ' + ', '.join(('more ' if t.sign > 0 else 'less ') + G.nodes[t.id].l
          for t in down if G.nodes[t.id].t == 'process'))
    top = sorted(G.ppr(['rapamycin']).items(), key=lambda kv: -kv[1])[:6]
    print('closest to rapamycin (PageRank): ' + ', '.join('%s %.3f' % kv for kv in top))
