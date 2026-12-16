"""TORmer, step 6: the realizer. It turns an answer plan into (a) the prompt the transformer reads and
(b) reference answers in English. The reference answers are the training targets of the model and the
fallback when the model's own sentence fails the check.
Strings carry markers: ⟦E:id⟧ is an entity token, ⟦<cap>⟧ capitalises the next token, ⟦<kag>⟧ etc. are control tokens.

Run:  python -m tormer.language.realizer
"""
import re
from collections.abc import Sequence

from tormer.graph.graph import Edge, arrow
from tormer.knowledge.base import KB
from tormer.reasoning.solver import LogicalForm, Plan

VERBS = {'P': ['activates', 'activate', 'inhibits', 'inhibit'],            # proteins and complexes
         'PR': ['promotes', 'promote', 'suppresses', 'suppress'],          # processes
         'M': ['raises the level of', 'raise the level of', 'lowers the level of', 'lower the level of'],   # molecules
         'S': ['promotes', 'promote', 'reduces', 'reduce']}                # states and diseases
PVERBS = {'P': ['increases the activity of', 'decreases the activity of'], 'M': ['raises the level of', 'lowers the level of'],
          'PR': ['increases', 'decreases'], 'S': ['increases', 'decreases']}
# Words that carry a sign. The answer check reads them back from generated text.
POS_WORDS = ['activates', 'activate', 'promotes', 'promote', 'raises', 'raise', 'extends', 'extend', 'increases', 'increase', 'activators']
NEG_WORDS = ['inhibits', 'inhibit', 'suppresses', 'suppress', 'lowers', 'lower', 'reduces', 'reduce', 'shortens', 'shorten',
             'decreases', 'decrease', 'inhibitors']
NEUTRAL = {'phos': ['phosphorylates', 'phosphorylate'], 'bind': ['binds', 'bind']}
SIGN_TOK = {1: '⟦<+>⟧', -1: '⟦<->⟧', 0: '⟦<0>⟧'}
NO = 'The knowledge graph '
ARROWS = (' → ', ' ⊣ ', ' — ')
Lines = list[str]                 # (the class below has a method named list, so its signatures use this name)


class Realizer:
    def __init__(self, kb: type[KB] = KB) -> None:
        self.kb, self.by_id = kb, kb.by_id

    def E(self, i: str) -> str:
        return '⟦E:%s⟧' % i

    def pl(self, i: str) -> bool:
        return bool(self.by_id[i].pl)

    def np(self, i: str, start: bool = False) -> str:
        """Noun phrase: the article where the entity takes one, a capital letter at the start of a sentence."""
        e = self.by_id[i]
        if e.the:
            return ('The ' if start else 'the ') + self.E(i)
        return ('⟦<cap>⟧' if start and e.c else '') + self.E(i)

    def cls(self, i: str) -> str:
        return {'molecule': 'M', 'process': 'PR', 'state': 'S', 'disease': 'S'}.get(self.by_id[i].t, 'P')

    def verb(self, sign: int, obj: str, pl: bool) -> str:
        o = self.by_id[obj]
        if sign > 0 and o.vp:
            return o.vp[int(pl)]
        if sign < 0 and o.vm:
            return o.vm[int(pl)]
        return VERBS[self.cls(obj)][(0 if sign > 0 else 2) + int(pl)]

    def pert_verb(self, sign: int, obj: str) -> str:
        o = self.by_id[obj]
        if sign > 0 and o.vp:
            return o.vp[0]
        if sign < 0 and o.vm:
            return o.vm[0]
        return PVERBS[self.cls(obj)][0 if sign > 0 else 1]

    def neutral(self, e: Edge, pl: bool) -> str:
        return NEUTRAL.get(e.mech or '', ['acts on', 'act on'])[int(pl)]

    def list(self, items: Sequence[str]) -> str:
        return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1] if items else ''

    def lp(self, i: str) -> str:
        return self.by_id[i].lp or 'at ' + self.np(i)

    def site_phrase(self, site: str, paren: bool = False) -> str:
        """"at Thr308" or "on TSC2 at Ser939/Thr1462"; an entity name in a site string becomes an entity token again."""
        m = re.match(r'(\S+) (.+)$', site)
        name = next((e for e in self.kb.entities if e.l == m.group(1)), None) if m else None
        if not (m and name):
            return site if paren else 'at ' + site
        if paren:
            return self.E(name.id) + ' ' + m.group(2)
        return 'on %s at %s' % (self.E(name.id), m.group(2))

    def clause(self, e: Edge, start: bool = False, subj: bool = True, plural: bool | None = None, mech: bool = False) -> str:
        """One fact as a clause. start: sentence-initial subject; subj=False: no subject (after "which"); mech: add the mechanism."""
        pl = self.pl(e.s) if plural is None else plural
        sub = self.np(e.s, start) + ' ' if subj else ''
        if e.kind == 'part':
            return sub + ('are components of ' if pl else 'is a component of ') + self.np(e.o)
        if e.kind == 'loc':
            return sub + ('are' if pl else 'is') + ' located ' + self.lp(e.o)
        if e.kind == 'treat':
            return sub + ('have' if pl else 'has') + ' shown clinical benefit in ' + self.np(e.o)
        if e.kind == 'cause':
            return (('Mutations in ' if start else 'mutations in ') + self.np(e.s) + ' are' if subj else 'whose mutations are') + ' linked to ' + self.np(e.o)
        if e.sign == 0:
            return sub + self.neutral(e, pl) + ' ' + self.np(e.o)
        s = sub + self.verb(e.sign, e.o, pl) + ' ' + self.np(e.o)
        if mech and e.mech:
            s += ' ' + self.kb.mech[e.mech]
            if e.site:
                s += ' ' + re.sub('^on ', 'of ', self.site_phrase(e.site)) if e.mech == 'phos' else ' (' + self.site_phrase(e.site, True) + ')'
        return s

    def chain(self, edges: Sequence[Edge], start: bool) -> str:
        """A route as one sentence: "X inhibits A, which activates B, which ..."."""
        s = self.clause(edges[0], start=start)
        for prev, e in zip(edges, edges[1:]):
            s += ', which ' + self.clause(e, subj=False, plural=self.pl(prev.o))
        return s

    def arrow(self, edges: Sequence[Edge]) -> str:
        return arrow(edges, self.by_id, ARROWS)

    def pert_np(self, x: str, direction: int, start: bool = False) -> str:
        """The perturbation as a noun phrase: "inhibition of mTORC1", "a lack of amino acids", "treatment with rapamycin"."""
        t, up = self.by_id[x].t, direction > 0
        cap = lambda s: s[0].upper() + s[1:] if start else s
        if t == 'molecule':
            return cap('a high level of ' if up else 'a lack of ') + self.np(x)
        if t == 'drug':
            return cap('treatment with ' if up else 'the absence of ') + self.np(x)
        if t == 'process':
            return cap('an increase in ' if up else 'suppression of ') + self.np(x)
        if t in ('state', 'disease'):
            return self.np(x, start) if up else cap('the absence of ') + self.np(x)
        return cap('activation of ' if up else 'inhibition of ') + self.np(x)

    # ---------- the prompt: what the transformer reads ----------
    def fact(self, e: Edge) -> str:
        if e.kind != 'reg':
            return self.E(e.s) + '⟦<%s>⟧' % ('loc@' if e.kind == 'loc' else e.kind) + self.E(e.o)
        return (self.E(e.s) + SIGN_TOK[e.sign] + ('⟦m:%s⟧' % e.mech if e.mech else '') + self.E(e.o)
                + (' ' + self.site_phrase(e.site, True) if e.site else '') + ('⟦<cond>⟧' if e.cond else ''))

    def lf(self, p: LogicalForm) -> str:
        it, E = p.intent, self.E
        s = '⟦I:%s⟧' % it
        if it in ('EFFECT', 'SITE'):
            s += E(p.x) + E(p.y)
        elif it == 'YESNO':
            s += E(p.x) + SIGN_TOK[p.claim] + E(p.y)
        elif it == 'PERTURB':
            s += E(p.x) + ('⟦<up>⟧' if p.dir > 0 else '⟦<down>⟧') + (E(p.y) if p.y else '')
        elif it == 'OUT':
            s += E(p.x) + (SIGN_TOK[p.filter] if p.filter else '')
        elif it == 'IN':
            s += E(p.y) + (SIGN_TOK[p.filter] if p.filter else '') + ('⟦<drug>⟧' if p.type == 'drug' else '')
        elif it == 'KINASES':
            s += E(p.y)
        elif it not in ('TEXT', 'OOD'):
            s += E(p.x)
        return s

    def prompt(self, p: Plan) -> str:
        s = '⟦<kag>⟧' + self.lf(p) + '⟦<f>⟧'
        if p.effects is not None:
            s += '⟦<;>⟧'.join(('⟦<up>⟧' if t.sign > 0 else '⟦<down>⟧') + self.E(t.id) for t in p.effects)
        else:
            s += '⟦<;>⟧'.join(self.fact(e) for e in p.facts)
        if p.res:
            s += '⟦<res>⟧⟦<%s>⟧' % p.res.kind + SIGN_TOK[p.res.sign]
            s += '⟦<yes>⟧' if p.yes == 1 else '⟦<no>⟧' if p.yes == 0 else ''
            s += ('⟦<fb>⟧' if p.fb else '') + ('⟦<cond>⟧' if p.cond else '')
        return s + '⟦<a>⟧'

    # ---------- reference answers (v = 0 or 1: two wordings of the same plan) ----------
    def effect_body(self, p: Plan, v: int, sign: int, headline: str | None = None) -> str:
        x, y, e0 = p.x, p.y, p.facts[0]
        if p.res.kind == 'direct':
            flags = (' This holds only under specific conditions.' if p.cond else '') + (' This relation closes a feedback loop.' if p.fb else '')
            if headline:
                return headline + (' ' + self.clause(e0, start=True, mech=True) + '.' if e0.mech or e0.site else '') + flags
            return self.clause(e0, start=True, mech=True) + '.' + flags
        flags = (' One step of this route holds only under specific conditions.' if p.cond else '') + (' This route runs through a feedback loop.' if p.fb else '')
        if headline:
            return headline + (' The route: ' + self.chain(p.facts, False) if v else ' ' + self.chain(p.facts, True)) + '.' + flags
        vb = self.verb(sign, y, self.pl(x))
        if v:
            return '%s %s %s, but not directly. The route: %s.' % (self.np(x, True), vb, self.np(y), self.chain(p.facts, False)) + flags
        return '%s indirectly %s %s. %s.' % (self.np(x, True), vb, self.np(y), self.chain(p.facts, True)) + flags

    def grouped(self, x: str, facts: Sequence[Edge], v: int) -> str:
        """Groups list facts by the verb phrase they share: "X activates A and B. It inhibits C."."""
        pl = self.pl(x)
        groups: dict[str, list[str]] = {}
        out: list[str | tuple[str, list[str]]] = []
        for e in facts:
            if e.kind == 'cause':
                out.append(self.clause(e, start=True) + '.')
                continue
            full = self.clause(e, subj=False, plural=pl)
            obj = self.lp(e.o) if e.kind == 'loc' else self.np(e.o)
            head = full[:len(full) - len(obj)]
            if head not in groups:
                groups[head] = []
                out.append((head, groups[head]))
            groups[head].append(obj)
        res: list[str] = []
        first = True
        for q in out:
            if isinstance(q, str):
                res.append(q)
                continue
            res.append((self.np(x, True) if first or v else 'They' if pl else 'It') + ' ' + q[0] + self.list(q[1]) + '.')
            first = False
        return ' '.join(res)

    def answer(self, p: Plan, v: int = 0) -> str:
        it, np, pl, L = p.intent, self.np, self.pl, self.list
        with_site = lambda i, e: np(i) + (' (%s)' % self.site_phrase(e.site, True) if e.site else '')
        if it in ('EFFECT', 'YESNO'):
            if p.res.kind == 'none':
                return NO + 'contains no regulatory route from %s to %s.' % (np(p.x), np(p.y))
            pre = ('Yes. ' if p.yes else 'No. ') if it == 'YESNO' else ''
            if p.res.sign == 0:
                return pre + self.clause(p.facts[0], start=True) + '.'
            return pre + self.effect_body(p, v, p.res.sign)
        if it == 'PERTURB':
            if p.effects is not None:
                if not p.effects:
                    return NO + 'lists no unambiguous downstream effects of %s.' % self.pert_np(p.x, p.dir)
                groups: dict[str, list[str]] = {}
                for t in p.effects:
                    groups.setdefault(self.pert_verb(t.sign, t.id), []).append(np(t.id))
                return ' '.join(('It' if i and not v else self.pert_np(p.x, p.dir, True)) + ' ' + vb + ' ' + L(objs) + '.'
                                for i, (vb, objs) in enumerate(groups.items()))
            if p.res.kind == 'none':
                return NO + 'contains no regulatory route from %s to %s.' % (np(p.x), np(p.y))
            return self.effect_body(p, v, p.res.sign, '%s %s %s.' % (self.pert_np(p.x, p.dir, True), self.pert_verb(p.res.sign, p.y), np(p.y)))
        if it == 'OUT':
            if not p.facts:
                return NO + ('lists nothing that %s %s.' % (np(p.x), ('activate' if p.filter > 0 else 'inhibit') + ('' if pl(p.x) else 's'))
                             if p.filter else 'lists no relations that start at %s.' % np(p.x))
            return self.grouped(p.x, p.facts, v)
        if it == 'IN':
            if self.by_id[p.y].t == 'compartment':
                return 'Found %s: %s.' % (self.lp(p.y), L([np(e.s) for e in p.facts])) if p.facts else NO + 'places nothing %s.' % self.lp(p.y)
            drug = p.type == 'drug'
            if not p.facts:
                if drug:
                    return NO + 'lists no drugs that %s %s.' % (self.verb(p.filter, p.y, True) if p.filter else 'act on', np(p.y))
                return NO + 'lists no %s of %s.' % ('activators' if p.filter > 0 else 'inhibitors' if p.filter < 0 else 'regulators', np(p.y))
            parts: list[str] = []
            for sg in (1, -1):
                names = L([np(e.s) for e in p.facts if e.sign == sg])
                if names:
                    parts.append('Drugs that %s %s: %s.' % (self.verb(sg, p.y, True), np(p.y), names) if drug
                                 else '%s %s: %s.' % ('Activators of' if sg > 0 else 'Inhibitors of', np(p.y), names))
            return ' '.join(parts + [self.clause(e, start=True) + '.' for e in p.facts if e.sign == 0])
        if it == 'PARTS':
            return '%s %s %s.' % (np(p.x, True), 'consist of' if pl(p.x) else 'consists of', L([np(e.s) for e in p.facts])) if p.facts else NO + 'lists no components of %s.' % np(p.x)
        if it == 'PARTOF':
            return '%s %s %s.' % (np(p.x, True), 'are components of' if pl(p.x) else 'is a component of', L([np(e.o) for e in p.facts])) if p.facts else NO + 'does not list %s as a component of any complex.' % np(p.x)
        if it == 'SITE':
            if not p.facts:
                return NO + 'records no phosphorylation of %s by %s.' % (np(p.y), np(p.x))
            e = p.facts[0]
            base = '%s %s %s' % (np(p.x, True), self.neutral(e, pl(p.x)), np(p.y))
            return base + ' ' + self.site_phrase(e.site) + '.' if e.site else base + '. ' + NO + 'does not record the site.'
        if it == 'SUBSTR':
            return '%s %s %s.' % (np(p.x, True), 'phosphorylate' if pl(p.x) else 'phosphorylates', L([with_site(e.o, e) for e in p.facts])) if p.facts else NO + 'lists no substrates of %s.' % np(p.x)
        if it == 'KINASES':
            return 'Kinases that phosphorylate %s: %s.' % (np(p.y), L([with_site(e.s, e) for e in p.facts])) if p.facts else NO + 'lists no kinases that phosphorylate %s.' % np(p.y)
        if it == 'WHERE':
            be = 'are' if pl(p.x) else 'is'
            return '%s %s located %s.' % (np(p.x, True), be, L([self.lp(e.o) for e in p.facts])) if p.facts else NO + 'does not record where %s %s located.' % (np(p.x), be)
        if it == 'DIS':
            if not p.facts:
                return NO + 'lists no genes or drugs for %s.' % np(p.x)
            parts, c, tr = [], [e for e in p.facts if e.kind == 'cause'], [e for e in p.facts if e.kind == 'treat']
            if c:
                parts.append('Genes whose mutations are linked to %s: %s.' % (np(p.x), L([np(e.s) for e in c])))
            if tr:
                parts.append('Drugs with shown clinical benefit: %s.' % L([np(e.s) for e in tr]))
            return ' '.join(parts + [self.clause(e, start=True) + '.' for e in p.facts if e.kind == 'reg'])
        raise ValueError('no template for ' + str(it))

    def variants(self, p: Plan) -> Lines:
        a, b = self.answer(p, 0), self.answer(p, 1)
        return [a] if a == b else [a, b]

    def plain(self, s: str) -> str:
        """Marked string -> plain text, without the tokenizer."""
        label = lambda m: self.by_id[m.group(1)].l
        s = re.sub(r'⟦<cap>⟧⟦E:([^⟧]+)⟧', lambda m: label(m)[0].upper() + label(m)[1:], s)
        return re.sub(r'⟦[^⟧]*⟧', '', re.sub(r'⟦E:([^⟧]+)⟧', label, s))

    def notes(self, p: Plan) -> tuple[Lines, Lines]:
        """Sentences the pipeline adds before and after the model's answer. They are composed here, not generated."""
        pre: list[str] = []
        post: list[str] = []
        P = self.plain
        if p.swapped:
            pre.append(P('The graph has no route from %s to %s; the reverse direction exists.' % (self.np(p.y), self.np(p.x))))
        if p.extra:
            e = p.extra[0]
            pre.append(P('%s %s %s, so the answer refers to %s.' % (self.np(e.s, True), 'are components of' if self.pl(e.s) else 'is a component of',
                                                               self.list([self.np(q.o) for q in p.extra]), self.np(e.o))))
        for e in p.facts or []:
            if e.cond and e.note:
                post.append('Condition (%s): %s.' % (self.arrow([e]), e.note))
            if e.sum and e.note and p.res:
                post.append('Shortcut: %s runs %s.' % (self.arrow([e]), re.sub('^shortcut: ', '', e.note)))
        if p.opp:
            post.append('The graph also holds an opposing route, net %s%s: %s.' % ('activating' if p.opp.sign > 0 else 'inhibiting',
                        ' and through a feedback loop' if p.opp.fb else ' and conditional' if p.opp.cond else '', self.arrow(p.opp.edges)))
        return pre, post


if __name__ == '__main__':
    from tormer.graph.graph import Graph
    from tormer.reasoning.solver import Solver
    S, R = Solver(Graph()), Realizer()
    for lf in (LogicalForm(intent='EFFECT', x='insulin', y='S6K1'),
               LogicalForm(intent='YESNO', x='AMPK', y='mTORC1', claim=1),
               LogicalForm(intent='PERTURB', x='amino_acids', dir=-1),
               LogicalForm(intent='PERTURB', x='rapamycin', dir=1, y='autophagy'),
               LogicalForm(intent='IN', y='mTORC1', filter=-1),
               LogicalForm(intent='SUBSTR', x='mTORC1'),
               LogicalForm(intent='PARTS', x='mTORC2')):
        p = S.solve(lf)
        pre, post = R.notes(p)
        print('\nprompt:  ' + R.prompt(p))
        for v in R.variants(p):
            print('answer:  ' + R.plain(v))
        for n in pre + post:
            print('note:    ' + n)
