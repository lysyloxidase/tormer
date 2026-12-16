"""TORmer, step 5: the KAG solver. It executes the logical form of a question on the knowledge graph and
returns an answer plan: the facts used, the result of the reasoning, the edges touched.
Natural language is added afterwards (realizer.py).

Logical forms:  EFFECT x y | YESNO x y claim | PERTURB x dir [y] | OUT x [filter] | IN y [filter] [type]
                PARTS x | PARTOF x | SITE x y | SUBSTR x | KINASES y | WHERE x | DIS x | DEFINE x

Run:  python -m tormer.reasoning.solver
"""
from collections.abc import Sequence

from tormer.graph.graph import Edge, Graph, signed
from tormer.knowledge.base import Obj


def top(edges: Sequence[Edge], n: int = 6) -> list[Edge]:
    return sorted(edges, key=lambda e: (e.cond, -e.w, e.i))[:n]


class Solver:
    def __init__(self, graph: Graph) -> None:
        self.g = graph

    def effect_core(self, x: str, y: str) -> Obj:
        """Net effect of x on y: a direct relation, or the main route through the graph (plus an opposing route)."""
        G, p = self.g, Obj(x=x, y=y, facts=[], extra=[], res=Obj(kind='none', sign=0))
        if x == y:
            return p
        direct, target = top(G.out_e(x, lambda e: e.o == y), 9), y
        if not any(signed(e) for e in direct):
            lift = G.lift_target(y)
            if lift and lift.o != x:
                target, p.extra = lift.o, [lift]
        r = G.routes(x, target)
        if not r or all(e.kind == 'part' for e in r.main.edges):
            p.extra = []
            if direct:
                p.facts, p.res = [direct[0]], Obj(kind='direct', sign=0)
            return p
        if target != y:
            p.y = target
        p.update(facts=r.main.edges, cond=r.main.cond, fb=r.main.fb, opp=r.opp)
        p.res = Obj(kind='direct' if len(r.main.edges) == 1 else 'indirect', sign=r.main.sign)
        return p

    def solve(self, lf: Obj) -> Obj:
        G, it = self.g, lf.intent
        phos = lambda e: e.mech == 'phos'
        if it in ('EFFECT', 'YESNO'):
            p = self.effect_core(lf.x, lf.y)
            if p.res.kind == 'none' and it == 'EFFECT':
                r = self.effect_core(lf.y, lf.x)
                if r.res.kind != 'none':
                    p, r.swapped = r, True
            if it == 'YESNO':
                p.claim = lf.claim or 0
                p.yes = None if p.res.kind == 'none' else 1 if p.claim == 0 or p.res.sign == p.claim else 0
        elif it == 'PERTURB' and lf.y:
            p = self.effect_core(lf.x, lf.y)
            p.dir = lf.dir
            if p.res.sign == 0:
                p.update(res=Obj(kind='none', sign=0), facts=[], extra=[], opp=None, cond=False, fb=False)
            else:
                p.res = Obj(kind=p.res.kind, sign=lf.dir * p.res.sign)
        elif it == 'PERTURB':
            every = G.propagate(lf.x, lf.dir)
            pick = [t for t in every if G.nodes[t.id].t in ('process', 'disease')][:6]
            if len(pick) < 3:
                for t in every:
                    if len(pick) >= 4:
                        break
                    if not any(t is q for q in pick):
                        pick.append(t)
            p = Obj(x=lf.x, dir=lf.dir, facts=[], effects=[Obj(id=t.id, sign=t.sign) for t in pick], paths=[t.route for t in pick])
        elif it == 'OUT':
            x, extra = lf.x, []
            if not G.out_e(x, signed):                           # a component answers for its complex
                ps = G.out_e(x, lambda e: e.kind == 'part')
                if ps and G.out_e(ps[0].o, signed):
                    extra, x = ps, ps[0].o
            p = Obj(x=x, filter=lf.filter or 0, extra=extra,
                    facts=top(G.out_e(x, lambda e: not lf.filter or (e.kind == 'reg' and e.sign == lf.filter))))
        elif it == 'IN':
            y, extra = lf.y, []
            if G.nodes[y].t == 'compartment':
                p = Obj(y=y, filter=0, type=None, facts=top(G.in_e(y, lambda e: e.kind == 'loc'), 8), extra=extra)
            else:
                sel = lambda node: G.in_e(node, lambda e: e.kind == 'reg' and (not lf.filter or e.sign == lf.filter)
                                          and (not lf.type or G.nodes[e.s].t == lf.type))
                found = sel(y)
                if not found:
                    lift = G.lift_target(y)
                    if lift:
                        y, extra = lift.o, [lift]
                        found = sel(y)
                p = Obj(y=y, filter=lf.filter or 0, type=lf.type, facts=top(found), extra=extra)
        elif it == 'PARTS':
            p = Obj(x=lf.x, facts=G.in_e(lf.x, lambda e: e.kind == 'part'))
        elif it == 'PARTOF':
            p = Obj(x=lf.x, facts=G.out_e(lf.x, lambda e: e.kind == 'part'))
        elif it == 'SITE':
            y, extra = lf.y, []
            sel = lambda yy: sorted(top(G.out_e(lf.x, lambda e: e.o == yy and phos(e)), 3), key=lambda e: 0 if e.site else 1)
            found = sel(y)
            if not found:
                lift = G.lift_target(y)
                if lift and sel(lift.o):
                    found, y, extra = sel(lift.o), lift.o, [lift]
            p = Obj(x=lf.x, y=y, facts=found[:1], extra=extra)
        elif it == 'SUBSTR':
            p = Obj(x=lf.x, facts=top(G.out_e(lf.x, phos)))
        elif it == 'KINASES':
            y, extra, found = lf.y, [], G.in_e(lf.y, phos)
            if not found:
                lift = G.lift_target(y)
                if lift:
                    y, extra = lift.o, [lift]
                    found = G.in_e(y, phos)
            p = Obj(y=y, facts=top(found), extra=extra)
        elif it == 'WHERE':
            p = Obj(x=lf.x, facts=G.out_e(lf.x, lambda e: e.kind == 'loc'))
        elif it == 'DIS':
            p = Obj(x=lf.x, facts=top(G.in_e(lf.x, lambda e: e.kind in ('cause', 'treat') or signed(e))))
        elif it == 'DEFINE':
            p = Obj(x=lf.x, facts=[])
        else:
            raise ValueError('unknown intent ' + str(it))
        p.intent = it
        used = [e.i for e in (p.facts or []) + (p.extra or [])] + [e.i for q in p.paths or [] if q for e in q.edges]
        p.used = list(dict.fromkeys(used))
        return p

    def enumerate(self) -> list[Obj]:
        """Every sensible logical form on this graph (used to build training data and tests)."""
        G, ids = self.g, list(self.g.nodes)
        out: list[Obj] = []
        t = lambda x: G.nodes[x].t
        for x in ids:
            if not G.steps(x):
                continue
            reach = G.search(x)
            for y in ids:
                if x == y or t(y) == 'compartment':
                    continue
                lift = G.lift_target(y)
                if not G.out_e(x, lambda e: e.o == y) and y not in reach and not (lift and lift.o in reach):  # noqa: B023
                    continue
                out.append(Obj(intent='EFFECT', x=x, y=y))
                out += [Obj(intent='YESNO', x=x, y=y, claim=c) for c in (1, -1, 0)]
                if t(x) != 'disease':
                    out += [Obj(intent='PERTURB', x=x, dir=d, y=y) for d in (1, -1)]
            out += [Obj(intent='PERTURB', x=x, dir=d) for d in (1, -1)]
        for x in ids:
            out.append(Obj(intent='DEFINE', x=x))
            if t(x) == 'compartment':
                out.append(Obj(intent='IN', y=x, filter=0))
                continue
            for f in (0, 1, -1):
                out += [Obj(intent='OUT', x=x, filter=f), Obj(intent='IN', y=x, filter=f)]
            if t(x) == 'complex' or G.in_e(x, lambda e: e.kind == 'reg' and t(e.s) == 'drug'):
                out += [Obj(intent='IN', y=x, filter=f, type='drug') for f in (0, 1, -1)]
            out += [Obj(intent='PARTOF', x=x), Obj(intent='WHERE', x=x)]
            if t(x) == 'complex' or G.parts_of(x):
                out.append(Obj(intent='PARTS', x=x))
            if G.out_e(x, lambda e: e.mech == 'phos'):
                out.append(Obj(intent='SUBSTR', x=x))
            if G.in_e(x, lambda e: e.mech == 'phos') or G.lift_target(x):
                out.append(Obj(intent='KINASES', y=x))
            if t(x) == 'disease':
                out.append(Obj(intent='DIS', x=x))
            out += [Obj(intent='SITE', x=x, y=e.o) for e in G.out_e(x, lambda e: e.mech == 'phos')]
        return out


def is_empty(p: Obj) -> bool:
    """A plan with nothing to say: no route, or an empty list."""
    return p.res.kind == 'none' if p.res else not p.facts and not p.effects


if __name__ == '__main__':
    from tormer.graph.graph import arrow
    G = Graph()
    S = Solver(G)
    lfs = S.enumerate()
    count: dict[str, int] = {}
    for lf in lfs:
        count[lf.intent] = count.get(lf.intent, 0) + 1
    print('%d logical forms: %s' % (len(lfs), ', '.join('%s %d' % kv for kv in count.items())))
    print('with an answer in the graph: %d' % sum(1 for lf in lfs if lf.intent != 'DEFINE' and not is_empty(S.solve(lf))))
    for lf in (Obj(intent='EFFECT', x='insulin', y='S6K1'), Obj(intent='YESNO', x='AMPK', y='mTORC1', claim=1),
               Obj(intent='PERTURB', x='amino_acids', dir=-1), Obj(intent='KINASES', y='Akt'), Obj(intent='SITE', x='mTORC1', y='S6K1')):
        p = S.solve(lf)
        print('\n' + ' '.join('%s=%s' % kv for kv in lf.items()))
        if p.res:
            print('   result: %s, sign %+d%s' % (p.res.kind, p.res.sign, '' if p.yes is None else ', answer ' + ('yes' if p.yes else 'no')))
        if p.effects:
            print('   effects: ' + ', '.join('%s %+d' % (t.id, t.sign) for t in p.effects))
        for e in p.facts:
            print('   fact: %s%s' % (arrow([e], G.nodes), ' at ' + e.site if e.site else ''))
