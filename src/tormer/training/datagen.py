"""TORmer, step 7: builds the tokenizer and the training data of the transformer. Four tasks share one model:
    <parse> question <lf> logical form                      semantic parsing (question -> logical form)
    <kag> logical form <f> facts <res> result <a> answer    wording an answer plan (and counterfactual plans)
    <rag> passage <q> question <a> sentence                 picking the answering sentence of a passage
    <lm> text                                               plain language modelling on the corpus

Run:  python -m tormer datagen [seed]        (writes the folder out/)
"""
import copy
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from tormer.graph.graph import Graph
from tormer.knowledge.base import KB, Rng, write_bin
from tormer.language import grammar as QG
from tormer.language.realizer import Realizer
from tormer.language.text import MARK, Lexicon, Tokenizer, is_capitalized, train_bpe
from tormer.paths import OUT, data_checksums
from tormer.reasoning.solver import LogicalForm, Plan, Solver, is_empty

T = TypeVar('T')


@dataclass(slots=True)
class Sentence:
    """A sentence of a passage (t), the entities it names (ents) and its key words, entities included (items)."""
    t: str
    ents: list[str]
    items: list[tuple[str, str]]

CTX, MERGES = int(os.environ.get('TORMER_CTX', 128)), 1500
M32 = 0xFFFFFFFF


def fnv(s: str) -> int:
    """A hash of a string (FNV-1a, 32 bit). It decides which answer plans are held out for testing."""
    h = 0x811C9DC5
    for ch in s:
        h = ((h ^ ord(ch)) * 0x01000193) & M32
    return h


rng, plain_rng = Rng(7), Rng(3)
rnd: Callable[[], float] = rng.rnd            # the generator's random helpers; with_rng() swaps them for a while
pick: Callable[..., Any] = rng.pick
chance: Callable[[float], bool] = rng.chance
shuffle: Callable[..., Any] = rng.shuffle
G = Graph()
solver, R, lex = Solver(G), Realizer(), Lexicon(KB)
ents, by_id = KB.entities, KB.by_id
is_pl = lambda i: bool(by_id[i].pl)
ids = lambda f: [e.id for e in ents if f(e)]
POOL = {'any': ids(lambda e: True), 'nonComp': ids(lambda e: e.t != 'compartment'), 'comp': ids(lambda e: e.t == 'compartment'),
        'dis': ids(lambda e: e.t == 'disease'), 'cx': ids(lambda e: e.t == 'complex'), 'prot': ids(lambda e: e.t in ('protein', 'complex')),
        'actor': ids(lambda e: e.t not in ('compartment', 'disease'))}
class_of = lambda i: 'P' if by_id[i].t in ('protein', 'complex') else by_id[i].t
split_sents = lambda t: [s for s in re.split(r'(?<=[.!?])\s+', t) if s]
card_text = lambda e: (e.l[0].upper() + e.l[1:] if e.c else e.l) + ': ' + e.d
dump = lambda o: json.dumps(o, separators=(',', ':'), ensure_ascii=False)

# Content words of the corpus that none of the question frames uses (for the open slot {W}).
frame_words = set(re.findall('[a-z]+', dump([QG.F, QG.PERT, QG.PERT_Y, QG.PERT_0, QG.VERBS, QG.PRE, QG.SUF, QG.FILL, QG.STATE,
                                                QG.PASSIVE, QG.PASSIVE_EXTRA]).lower()))
CONTENT = sorted(w for w in set(re.findall(r'\b[a-z][a-z-]{4,}\b', ' '.join([c.t for c in KB.chunks] + [e.d for e in ents]), re.A))
                 if w not in frame_words and w not in lex.map)
SITES: dict[str, int] = {}                               # phosphorylation sites named in the graph and in the passages
for e in G.edges:
    SITES.update((m, 1) for m in re.findall(r'(?:Ser|Thr|Tyr)\d+', e.site or '', re.A))
for c in KB.chunks:
    SITES.update((m, 1) for m in re.findall(r'\b(?:Ser|Thr|Tyr)\d+\b', c.t, re.A))
SITE_LIST = sorted(SITES)


# ---------- questions ----------
PLAIN_PERT = {1: {'np': 'activation of {X}', 'cl': '{X} {is:X} activated'},
              -1: {'np': 'inhibition of {X}', 'cl': '{X} {is:X} inhibited'}}


def verb(sign: int) -> list[str]:
    """A verb of the given sign (1, -1, or 0 for a neutral one). The plain verbs of a sign (activate, inhibit) come up
    about four times in ten, because people use them most; their synonyms share the rest. The extra coin has its own
    random numbers, so that the generator's other draws shift as little as possible."""
    v = pick(QG.VERBS[sign])
    return QG.VERBS[sign][0] if sign and plain_rng.chance(0.35) else v


def pert(d: int, slot: str) -> str:
    """How a perturbation of X in direction d is put: as a noun phrase ('np', "loss of X") or as a clause ('cl',
    "X is missing"). The plain words (activation of X, inhibition of X, X is activated, X is inhibited) come up about
    four times in ten, for the same reason as the plain verbs."""
    p = pick(QG.PERT[d][slot])
    return PLAIN_PERT[d][slot] if plain_rng.chance(0.35) else p


def expand(frame: str, a: dict[str, Any]) -> str:
    """Fills the verb, perturbation and agreement slots of a frame. a = {'X':..., 'Y':..., 'sign':..., 'dir':...}."""
    s, sign = frame, a.get('sign')
    v = verb(sign if sign is not None else 1 if chance(0.5) else -1)
    v0, vp, vm = verb(0), verb(1), verb(-1)
    # a state is its own perturbation: "under hypoxia"
    st = bool(a.get('X')) and a.get('dir') == 1 and by_id[a['X']].t == 'state' and chance(0.8)
    if '{NP}' in s:
        s = s.replace('{NP}', pick(QG.STATE['np']) if st else pert(a['dir'], 'np'), 1)
    if '{CL}' in s:
        s = s.replace('{CL}', pick(QG.STATE['cl']) if st else pert(a['dir'], 'cl'), 1)
    if '{W}' in s:
        w1, w2 = pick(CONTENT), pick(CONTENT)
        s = s.replace('{W}', w1, 1).replace('{W2}', w2, 1)
    if a.get('X') and is_pl(a['X']):
        s = re.sub(r'\{X\} \{(V0?)s\}', r'{X} {\1}', s)
    for slot, word in (('{V0ed}', v0[2]), ('{V0s}', v0[1]), ('{V0}', v0[0]), ('{V+ed}', vp[2]), ('{V-ed}', vm[2]), ('{V+}', vp[0]),
                       ('{V-}', vm[0]), ('{Ved}', v[2]), ('{Ving}', v[3]), ('{Vs}', v[1]), ('{V}', v[0])):
        s = s.replace(slot, word)

    def agree(m: re.Match[str]) -> str:
        plural = bool(a.get(m.group(2))) and is_pl(a[m.group(2)])
        return {'does': ('does', 'do'), 'is': ('is', 'are'), 'has': ('has', 'have')}[m.group(1)][plural]
    return re.sub(r'\{(does|is|has):([XY])\}', agree, s)


def typo(w: str) -> str:
    i, r = 1 + int(rnd() * (len(w) - 2)), rnd()
    return w[:i] + w[i + 1:] if r < 0.4 else w[:i] + w[i + 1] + w[i] + w[i + 2:] if r < 0.75 else w[:i] + w[i] + w[i:]


MODS = {'P': [' activity', ' signaling', ' function', ' levels', ' expression'], 'process': [' rate', ' levels'],
        'molecule': [' levels', ' availability', ' concentration', ' supply']}
NOUNS = [' protein', ' kinase', ' complex', ' gene', ' pathway']


def ment(i: str, first: bool, sc: bool, mod: str) -> str:
    """An entity mention: article, entity marker, sometimes a capital letter or a trailing noun."""
    e = by_id[i]
    art = ('the ' if chance(0.92) else '') if e.the else 'the ' if chance(0.05) else ''
    m = '⟦E:%s⟧' % i
    if first and sc:
        if art:
            art = 'The '
        elif e.c:
            m = '⟦<cap>⟧' + m
    elif e.c and chance(0.03):
        m = '⟦<cap>⟧' + m
    return art + m + (mod or '')


def dress(s: str, a: dict[str, Any], plain: bool = False) -> str:
    """Turns an expanded frame into the marked question: fillers, typos, prefix, suffix, case, punctuation, mentions."""
    if not plain:
        for p, words in ((0.08, QG.FILL), (0.04, QG.GENERAL)):
            if chance(p):
                w = s.split(' ')
                at = 1 + int(rnd() * len(w))
                w.insert(at, pick(words))
                s = ' '.join(w)
        if chance(0.06):
            w = s.split(' ')
            c = [i for i, x in enumerate(w) if re.fullmatch('[a-z]{5,}', x)]
            if c:
                i = pick(c)
                w[i] = typo(w[i])
                s = ' '.join(w)
        pre = pick(QG.PRE)
        s = pre + s + pick(QG.SUF)
        if chance(0.14):
            s = re.sub(r'\b(what|where|who|how) is ', r"\1's ", s, count=1, flags=re.A)
            s = re.sub(r'\bdoes not ', "doesn't ", s, count=1, flags=re.A)
            s = re.sub(r'\bis not ', "isn't ", s, count=1, flags=re.A)
    r = rnd()
    if s[-1] not in '.?':
        s += '?' if r < 0.72 else '' if r < 0.95 else '.'
    sc = chance(0.55)
    mod_y = pick(MODS.get(class_of(a['Y']), [''])) if a.get('modY') and chance(0.18) and a.get('Y') else ''
    noun = lambda i: pick(NOUNS) if class_of(i) == 'P' and chance(0.05) else ''
    starts_with_entity = re.match(r'\{([XY])\}', s)

    def mention(m: re.Match[str]) -> str:
        k = m.group(1)
        mod = (mod_y or noun(a['Y'])) if k == 'Y' else noun(a['X']) if k == 'X' else ''
        return ment(a[k], m.start() == 0, sc, mod)
    s = re.sub(r'\{([XYZ])\}', mention, s)
    if sc and not starts_with_entity and re.match('[a-z]', s):
        s = s[0].upper() + s[1:]
    return s


def third(s: str, a: dict[str, Any]) -> str:
    """Now and then a third entity tags along ("... through mTORC1"); the logical form ignores it."""
    if not re.search(r'\{[XY]\}$', s) or not chance(0.1):
        return s
    z, n = pick(POOL['nonComp']), 0
    while z in (a.get('X'), a.get('Y')) and n < 20:
        z, n = pick(POOL['nonComp']), n + 1
    a['Z'] = z
    return s + pick(QG.THIRD)


def two(pa: Sequence[str], pb: Sequence[str]) -> tuple[str, str]:
    x, y, n = pick(pa), pick(pb), 0
    while y == x and n < 20:
        y, n = pick(pb), n + 1
    return x, y


def parse_example(intent: str) -> tuple[str, dict[str, Any]]:
    """One training question for the parser: (marked question, logical form)."""
    F, P = QG.F, POOL
    lf = {'intent': intent}
    if intent == 'EFFECT':
        pa = P['actor'] if chance(0.95) else P['nonComp']
        X, Y = two(pa, P['nonComp'] if chance(0.93) else P['any'])
        a = {'X': X, 'Y': Y, 'modY': True}
        fr = pick(F['EFFECT'])
        return dress(third(expand(fr, a), a), a), dict(lf, x=X, y=Y)
    if intent == 'YESNO':
        X, Y = two(P['actor'], P['nonComp'] if chance(0.93) else P['any'])
        claim = pick([1, 1, -1, -1, 0])
        fr = pick(F['YESNO']['v']) if claim != 0 and chance(0.72) else pick(F['YESNO'][claim])
        a = {'X': X, 'Y': Y, 'sign': claim, 'modY': True}
        s = expand(fr, a)
        s = s + '?' if re.fullmatch(r'\{X\} [a-z ]+ \{Y\}', s) or s.startswith('so ') else third(s, a)
        return dress(s, a), dict(lf, x=X, y=Y, claim=claim)
    if intent == 'PERTURB':
        with_y = chance(0.58)
        X, Y = two(P['actor'], P['nonComp'])
        d = (1 if chance(0.9) else -1) if by_id[X].t == 'state' else -1 if chance(0.6) else 1
        a = {'X': X, 'Y': Y if with_y else None, 'dir': d, 'modY': True}
        if with_y:
            fr = pick(QG.PERT_Y) if chance(0.8) else pick(QG.PERT[d]['only'])
            return dress(third(expand(fr, a), a), a), dict(lf, x=X, dir=d, y=Y)
        fr = pick(QG.PERT_0) if chance(0.85) else pick(QG.PERT[d]['only1'])
        return dress(expand(fr, a), a), dict(lf, x=X, dir=d)
    if intent == 'OUT':
        X, f = pick(P['nonComp']), pick([0, 0, 0, 1, -1])
        a = {'X': X, 'sign': f or None}
        return dress(expand(pick(F['OUT']['v'] if f else F['OUT'][0]), a), a), dict(lf, x=X, filter=f)
    if intent == 'IN':
        r = rnd()
        if r < 0.09:
            a = {'Y': pick(P['comp'])}
            return dress(expand(pick(F['IN']['at']), a), a), dict(lf, y=a['Y'], filter=0)
        Y, f = pick(P['nonComp']), pick([0, 0, 1, 1, -1, -1, -1])
        if r < 0.3:
            a, D = {'Y': Y, 'sign': f or None}, F['IN']['drug']
            fr = pick(D[0]) if f == 0 else pick(D[-1]) if f < 0 and chance(0.15) else pick(D['v'])
            return dress(expand(fr, a), a), dict(lf, y=Y, filter=f, type='drug')
        a = {'Y': Y, 'sign': f or None, 'modY': True}
        return dress(expand(pick(F['IN'][f]), a), a), dict(lf, y=Y, filter=f)
    if intent == 'PARTS':
        a = {'X': pick(P['cx']) if chance(0.7) else pick(P['prot'])}
        return dress(expand(pick(F['PARTS']), a), a), dict(lf, x=a['X'])
    if intent == 'PARTOF':
        X, two2 = pick(P['prot']), chance(0.3)
        a = {'X': X, 'Y': pick([c for c in P['cx'] if c != X]) if two2 else None}
        return dress(expand(pick(F['PARTOF2'] if two2 else F['PARTOF']), a), a), dict(lf, x=X)
    if intent == 'SITE':
        X, Y = two(P['prot'], P['prot'])
        a = {'X': X, 'Y': Y}
        return dress(expand(pick(F['SITE']), a), a), dict(lf, x=X, y=Y)
    if intent == 'SUBSTR':
        a = {'X': pick(P['prot'])}
        return dress(expand(pick(F['SUBSTR']), a), a), dict(lf, x=a['X'])
    if intent == 'KINASES':
        a = {'Y': pick(P['prot'])}
        return dress(expand(pick(F['KINASES']), a), a), dict(lf, y=a['Y'])
    if intent == 'WHERE':
        X, two2 = pick(P['nonComp']), chance(0.28)
        a = {'X': X, 'Y': pick(P['comp']) if two2 else None}
        return dress(expand(pick(F['WHERE2'] if two2 else F['WHERE']), a), a), dict(lf, x=X)
    if intent == 'DIS':
        a = {'X': pick(P['dis'])}
        return dress(expand(pick(F['DIS']), a), a), dict(lf, x=a['X'])
    if intent == 'DEFINE':
        a = {'X': pick(P['any'])}
        fr = pick(F['DEFINE'])
        q = dress(fr + ('?' if chance(0.5) else ''), a, True) if fr == '{X}' else dress(expand(fr, a), a)
        return q, dict(lf, x=a['X'])
    if intent == 'TEXT':
        r = rnd()
        if r < 0.45:
            X, Y = two(P['nonComp'], P['nonComp'])
            a = {'X': X, 'Y': Y, 'dir': pick([1, -1])}
            fr = pick(QG.OPEN2) if chance(0.3) else pick(F['TEXT2'])
            if fr == OPEN_PASSIVE:                       # "how is Y stabilized by X": the effect of X on Y, not a text question
                return dress(expand(fr, a), a), {'intent': 'EFFECT', 'x': X, 'y': Y}
            return dress(expand(fr, a), a), lf
        if r < 0.85:
            X = pick(P['any'])
            a = {'X': X, 'dir': pick([1, -1])}
            return dress(expand(pick(QG.OPEN1) if chance(0.5) else pick(F['TEXT1']), a), a), lf
        return dress(pick(F['TEXT0']), {}), lf
    if intent == 'OOD':
        if chance(0.3):
            q = pick(QG.OOD0)
            return dress(q, {}, chance(0.6)), lf
        i = int(rnd() * len(QG.OODF))
        fr = pick(QG.OODF[i])
        return dress(fr.replace('{%s}' % 'abcdef'[i], pick(QG.OODW['abcdef'[i]]), 1), {}), lf
    raise ValueError(intent)


PARSE_N = {'EFFECT': 4400, 'YESNO': 4800, 'PERTURB': 6400, 'OUT': 2800, 'IN': 4000, 'PARTS': 1100, 'PARTOF': 1300, 'SITE': 1100,
           'SUBSTR': 900, 'KINASES': 1000, 'WHERE': 1500, 'DIS': 900, 'DEFINE': 2700, 'TEXT': 4800, 'OOD': 1200}
OPEN_PASSIVE = 'how {is:Y} {Y} {W} by {X}'                # an open frame that is an effect question
N_PASSIVE = 660                                          # extra effect questions in the passive (15% of 4400)


def passive_example() -> tuple[str, dict[str, Any]]:
    """An effect question in the passive ("How is Y driven by X?"), with any verb of the grammar, of any sign."""
    P = POOL
    pa = P['actor'] if chance(0.95) else P['nonComp']
    X, Y = two(pa, P['nonComp'] if chance(0.93) else P['any'])
    a = {'X': X, 'Y': Y, 'modY': True}
    fr = pick(QG.PASSIVE).replace('{P}', pick(QG.VERBS[pick([0, 1, -1])])[2])
    return dress(third(expand(fr, a), a), a), {'intent': 'EFFECT', 'x': X, 'y': Y}


N_PASSIVE_EXTRA = 280                                    # step 17: passive phrases that are in no verb list


def passive_extra_example() -> tuple[str, dict[str, Any]]:
    """An effect question in the passive with a phrase that is in no verb list ("How is PIP3 removed by PTEN?")."""
    P = POOL
    pa = P['actor'] if chance(0.95) else P['nonComp']
    X, Y = two(pa, P['nonComp'] if chance(0.93) else P['any'])
    a = {'X': X, 'Y': Y, 'modY': True}
    fr = pick(QG.PASSIVE).replace('{P}', pick(QG.PASSIVE_EXTRA))
    return dress(third(expand(fr, a), a), a), {'intent': 'EFFECT', 'x': X, 'y': Y}


def with_rng(r: Rng, plain: Rng, f: Callable[..., T], *args: Any) -> T:
    """Runs f with other random numbers: whatever f draws leaves the main sequence (and so the rest of the data) as it was."""
    global rnd, pick, chance, shuffle, plain_rng
    saved = rnd, pick, chance, shuffle, plain_rng
    rnd, pick, chance, shuffle, plain_rng = r.rnd, r.pick, r.chance, r.shuffle, plain
    try:
        return f(*args)
    finally:
        rnd, pick, chance, shuffle, plain_rng = saved


# ---------- counterfactual answer plans: same shape, different facts, so the model has to read the facts ----------
def counterfactual(p0: Plan) -> Plan:
    p = copy.deepcopy(p0)
    p.pop('opp', None)
    p.pop('paths', None)
    p.extra = []
    facts = p.facts or []
    present = dict.fromkeys([x for x in (p.x, p.y) if x] + [x for e in facts for x in (e.s, e.o)] + [t.id for t in p.effects or []])
    if chance(0.6):                                      # swap one entity for another of the same kind
        a = pick(list(present))
        cand = [b for b in POOL['any'] if class_of(b) == class_of(a) and b not in present]
        if cand:
            b = pick(cand)
            sw = lambda x: b if x == a else x
            p.x, p.y = p.x and sw(p.x), p.y and sw(p.y)
            for e in facts:
                e.s, e.o = sw(e.s), sw(e.o)
            for t in p.effects or []:
                t.id = sw(t.id)
    reg = [e for e in facts if e.kind == 'reg' and e.sign != 0]
    if reg and chance(0.55):                             # flip one sign
        pick(reg).sign *= -1
    if chance(0.3):                                      # change phosphorylation sites
        for e in facts:
            if e.kind == 'reg' and e.mech == 'phos' and chance(0.5):
                if chance(0.25):
                    e.site = None
                elif e.site and ' ' in e.site:
                    e.site = e.site.split(' ')[0] + ' ' + pick(SITE_LIST)
                else:
                    e.site = pick(SITE_LIST)
                    e.site += '/' + pick(SITE_LIST) if chance(0.3) else ''
    if chance(0.12) and reg:
        e = pick(reg)
        e.cond = not e.cond
    if p.effects:
        for t in p.effects:
            if chance(0.3):
                t.sign *= -1
        if len(p.effects) > 2 and chance(0.3):
            del p.effects[int(rnd() * len(p.effects))]
    if p.res:
        if p.res.sign != 0 and p.res.kind != 'none':     # the result follows from the changed facts
            sg = 1
            for e in facts:
                if e.kind == 'reg':
                    sg *= e.sign
            p.res.sign = (p.dir if p.intent == 'PERTURB' else 1) * sg
            p.cond = any(e.cond for e in facts)
            if chance(0.1):
                p.fb = not p.fb
            if p.intent == 'YESNO':
                p.yes = 1 if p.claim == 0 or p.res.sign == p.claim else 0
    elif len(facts) > 1 and chance(0.35):
        if chance(0.5):
            del facts[int(rnd() * len(facts))]
        else:
            shuffle(facts)
    return p


def main(seed: int = 7) -> tuple[dict[str, Any], int]:
    global rng, rnd, pick, chance, shuffle, plain_rng
    rng, plain_rng = Rng(seed), Rng(3)
    rnd, pick, chance, shuffle = rng.rnd, rng.pick, rng.chance, rng.shuffle
    os.makedirs(OUT, exist_ok=True)
    q: str | None
    seqs: list[tuple[str, list[tuple[str, bool]], str | None]] = []
    test: dict[str, list[Any]] = {'kag': [], 'rag': [], 'parse': []}
    stats: dict[str, Any] = {'tasks': {}, 'dropped': 0}
    add = lambda task, parts, answer: seqs.append((task, parts, answer))    # parts: [(string, read as a question?)]

    # (1) parsing
    for it, n in PARSE_N.items():
        for _ in range(n):
            q, lf = parse_example(it)
            add('parse', [('⟦<parse>⟧', False), (q, True), ('⟦<lf>⟧', False)], R.lf(LogicalForm(lf)))
    for _ in range(700):
        q, lf = parse_example(pick(list(PARSE_N)))
        test['parse'].append({'q': q, 'lf': lf})
    # (1b) effect questions in the passive. They have their own random numbers, do not shape the tokenizer and go into the
    # training part only (see below), so the rest of the data is exactly what it was before they were added.
    p_rng, p_plain = Rng(17), Rng(19)
    passive = [with_rng(p_rng, p_plain, passive_example) for _ in range(N_PASSIVE)]
    # (1c) step 17, the same way, with random numbers of their own again
    e_rng, e_plain = Rng(23), Rng(29)
    extra = [with_rng(e_rng, e_plain, passive_extra_example) for _ in range(N_PASSIVE_EXTRA)]

    # (2) wording answer plans. 7% of the plans are held out for testing; of the three big groups only a part is used.
    KEEP, n_plan = {'EFFECT': 0.72, 'YESNO': 0.3, 'PERTURB': 0.3}, 0
    for lf in solver.enumerate():
        if lf.intent == 'DEFINE':
            continue
        held, keep = fnv(dump(lf)) % 100 < 7, KEEP.get(lf.intent)
        if not held and keep is not None and (lf.intent != 'PERTURB' or lf.y is not None) and not chance(keep):
            continue
        p = solver.solve(lf)
        if is_empty(p):
            continue
        prompt, variants = R.prompt(p), R.variants(p)
        if held:
            if lf.intent not in ('EFFECT', 'YESNO', 'PERTURB') or chance(0.5):
                test['kag'].append({'lf': lf, 'prompt': prompt, 'variants': variants})
            continue
        n_plan += 1
        vi = int(rnd() * len(variants))
        add('kag', [(prompt, False)], variants[vi])
        if len(variants) > 1 and chance(0.12):
            add('kag', [(prompt, False)], variants[1 - vi])
        for _ in range(4 if not p.res else 1 if chance(0.42) else 0):   # list-type plans are few: more counterfactuals
            c = counterfactual(p)
            if not is_empty(c):
                add('kagCF', [(R.prompt(c), False)], pick(R.variants(c)))

    # (3) reading a passage: a question about one sentence of a passage, answered with that sentence
    passages = [(c.id, c.t, c.t, 40) for c in KB.chunks] + [('card:' + e.id, card_text(e), e.d, 13) for e in ents]
    STOPW = set(('the and for that this with from which when where their there these those than then also only both into such some '
                 'most more many much very been being have has had does did not are was were its but can may will would could about '
                 'between through during after before without within while because therefore thereby').split(' '))
    KFR = ['why {K}', 'how {K}', 'what about {K}', '{K}', 'explain {K}', 'is it true that {K}', 'why is it that {K}',
           'what does it mean that {K}', 'how is it that {K}', 'when {K}', 'tell me about {K}', 'why does {K}', 'how does {K}',
           'what {K}', 'what is said about {K}', 'what does the text say about {K}']
    KFR2 = ['is it true that {K}', 'why {K}', '{K} - why', 'how come {K}', '{K}', 'does the text say that {K}', 'so {K}']
    rag = []
    for pid, ptext, body, n in passages:
        sents: list[Sentence] = []
        for t in split_sents(body):
            sg = lex.segment(t, False)
            sents.append(Sentence(t=t, ents=list(dict.fromkeys(v for k, v, _, _ in sg if k == 'ent')),
                                  items=[(k, v) for k, v, _, _ in sg if k == 'ent' or (k in ('word', 'site') and len(v) >= 4 and v.lower() not in STOPW)]))
        first_with = lambda es: next((s for s in sents if all(e in s.ents for e in es)), None)  # noqa: B023 used in this loop only
        for _ in range(n):
            S = pick(sents)
            r = rnd()
            q = None
            target: Sentence | None = S
            if r < 0.22 and len(S.ents) >= 2:            # a question about two entities of the sentence
                X, Y = shuffle(S.ents[:])[:2]
                a: dict[str, Any] = {'X': X, 'Y': Y, 'sign': pick([1, -1, 0])}
                rr = rnd()
                fr = pick(QG.F['TEXT2']) if rr < 0.4 else pick(QG.F['EFFECT']) if rr < 0.7 else pick(QG.F['YESNO']['v']) if rr < 0.85 else pick(QG.F['YESNO'][0])
                q, target = dress(expand(fr, a), a), first_with([X, Y])
            elif r < 0.4 and len(S.ents) >= 1:           # a question about one entity
                X = pick(S.ents)
                a = {'X': X, 'Y': X, 'sign': pick([1, -1])}
                rr = rnd()
                fr = pick(QG.F['TEXT1']) if rr < 0.45 else pick(QG.F['OUT'][0]) if rr < 0.65 else pick(QG.F['IN'][0]) if rr < 0.8 else pick(QG.F['DEFINE'])
                q, target = dress(expand(fr, a), a), first_with([X])
            elif r < 0.8 and len(S.items) >= 2:           # a few key words of the sentence
                items = S.items
                n_keys = min(len(items), 2 + int(rnd() * 3))
                K = ['⟦E:%s⟧' % v if k == 'ent' else v.lower() if v.lower() == v or is_capitalized(v) else v
                     for k, v in (items[j] for j in sorted(shuffle(list(range(len(items))))[:n_keys]))]
                if chance(0.3):
                    K.insert(1, pick(['the', 'of', 'in', 'and', 'is', 'does', 'not', 'to', 'a']))
                q = pick(KFR).replace('{K}', ' '.join(K), 1)
                q += '?' if chance(0.7) else ''
                if chance(0.5) and re.match('[a-z]', q):
                    q = q[0].upper() + q[1:]
            else:                                        # the sentence itself with words left out
                w = [x for x in re.sub('[.,;:]', '', S.t).split(' ') if chance(0.62)]
                if len(w) < 3:
                    continue
                body_q = ' '.join(w)
                q = pick(KFR2).replace('{K}', body_q[0].lower() + body_q[1:], 1)
                q += '?' if chance(0.7) else ''
            if q and target:
                rag.append({'pid': pid, 'ptext': ptext, 'q': q, 'a': target.t})
    shuffle(rag)
    n_test = int(len(rag) * 0.08 + 0.5)
    test['rag'] = rag[:n_test]
    for ex in rag[n_test:]:
        add('rag', [('⟦<rag>⟧', False), (ex['ptext'], False), ('⟦<q>⟧', False), (ex['q'], True)], ex['a'])

    # (4) plain language modelling
    for c in KB.chunks:
        for _ in range(5):
            add('lm', [('⟦<lm>⟧', False), (c.t, False)], None)
    for e in ents:
        for _ in range(2):
            add('lm', [('⟦<lm>⟧', False), (card_text(e), False)], None)
    for e in G.edges:
        add('lm', [('⟦<lm>⟧', False), (R.plain(R.clause(e, start=True, mech=True) + '.'), False)], None)

    # ---------- tokenizer: byte-pair encoding learned from the words of all training strings ----------
    wf: dict[str, int] = {}
    chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'")

    def count_text(s: str, query: bool, weight: int) -> None:
        for part in MARK.split(s):
            if not part or part[0] == '⟦':
                continue
            for k, v, _, _ in lex.segment(part, query):
                if k == 'word' or (k == 'site' and v not in SITES):
                    w = v.lower() if is_capitalized(v) else v
                    wf[w] = wf.get(w, 0) + weight
                    chars.update(w)
    for _task, parts, answer in seqs:
        for s, query in parts:
            count_text(s, query, 1)
        if answer:
            count_text(answer, False, 1)
    for w in QG.GENERAL:
        wf[w] = wf.get(w, 0) + 3
    for t in test['parse']:                              # weight 0: test questions do not shape the tokenizer
        count_text(t['q'], True, 0)
    print('training the tokenizer on %d different words ...' % len(wf), flush=True)
    definition: dict[str, Any] = {'merges': train_bpe([(w, f) for w, f in wf.items() if f > 0], MERGES), 'sites': SITE_LIST, 'chars': sorted(chars)}
    with open(os.path.join(OUT, 'tokenizer.json'), 'w', encoding='utf-8') as f:
        json.dump(definition, f, ensure_ascii=False)
    tok = Tokenizer(KB, definition)
    S = tok.S

    # ---------- encode, split, write ----------
    enc: list[tuple[str, list[int], int]] = []
    for task, parts, answer in seqs:
        ids = []
        for s, query in parts:
            ids += tok.encode_marked(s, query)
        if task == 'rag':
            ids.append(S['<a>'])                           # (answer plans already end with <a>)
        astart = 1 if task == 'lm' else len(ids)           # the loss is computed from this position on
        if answer:
            ids += tok.encode(answer, False) if task == 'rag' else tok.encode_marked(answer, False)
        ids.append(S['<eos>'])
        if len(ids) > CTX:
            stats['dropped'] += 1
            continue
        enc.append((task, ids, astart))
        st = stats['tasks'].setdefault(task, {'n': 0, 'tokens': 0, 'maxLen': 0})
        st['n'], st['tokens'], st['maxLen'] = st['n'] + 1, st['tokens'] + len(ids), max(st['maxLen'], len(ids))
    shuffle(enc)
    n_val = int(len(enc) * 0.025 + 0.5)
    train = enc[n_val:]
    for qs, r_ins in ((passive, p_rng), (extra, e_rng)):  # the added questions, at random places of the training part
        for q, lf in qs:
            ids = [S['<parse>']] + tok.encode_marked(q, True) + [S['<lf>']]
            ids, astart = ids + tok.encode_marked(R.lf(LogicalForm(lf)), False) + [S['<eos>']], len(ids)
            if len(ids) > CTX:
                stats['dropped'] += 1
                continue
            train.insert(int(r_ins.rnd() * (len(train) + 1)), ('parse', ids, astart))
            st = stats['tasks']['parse']
            st['n'], st['tokens'], st['maxLen'] = st['n'] + 1, st['tokens'] + len(ids), max(st['maxLen'], len(ids))
    enc = enc[:n_val] + train
    for name, part in (('val.bin', enc[:n_val]), ('train.bin', enc[n_val:])):
        write_bin(os.path.join(OUT, name), part, len(tok.vocab), CTX)
    with open(os.path.join(OUT, 'test.json'), 'w', encoding='utf-8') as f:
        json.dump(test, f, ensure_ascii=False)
    def count(o: Any) -> int:
        return (len(o) if o and isinstance(o[0], str) else sum(count(x) for x in o)) if isinstance(o, list) else sum(count(x) for x in o.values())

    stats.update(vocab=len(tok.vocab), ctx=CTX, merges=len(definition['merges']), words=len(wf), sequences=len(enc), train=len(enc) - n_val,
                 val=n_val, tokens=sum(len(ids) for _, ids, _ in enc), plans=n_plan, heldOut={k: len(v) for k, v in test.items()},
                 sites=len(SITE_LIST), frames=count([QG.F, QG.PERT, QG.PERT_Y, QG.PERT_0, QG.OPEN1, QG.OPEN2, QG.STATE, QG.THIRD, QG.PASSIVE]))
    with open(os.path.join(OUT, 'datagen.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=1)
    seen: dict[str, int] = {}
    sample: list[str] = []
    for task, ids, astart in enc:
        seen[task] = seen.get(task, 0) + 1
        if seen[task] <= 14:
            sample.append('[%s] %s  =>  %s' % (task, tok.decode(ids[:astart], special=True), tok.decode(ids[astart:], special=True)))
    with open(os.path.join(OUT, 'samples.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted(sample)) + '\n')

    # ---------- counterfactual versions of the held-out answer plans (for the evaluation), with their own seed ----------
    rng = Rng(11)
    rnd, pick, chance, shuffle = rng.rnd, rng.pick, rng.chance, rng.shuffle
    cf = []
    for lf in solver.enumerate():
        if lf.intent == 'DEFINE' or fnv(dump(lf)) % 100 >= 7:
            continue
        p = solver.solve(lf)
        if is_empty(p):
            continue
        c = counterfactual(p)
        if not is_empty(c) and R.prompt(c) != R.prompt(p):
            cf.append({'lf': lf, 'prompt': R.prompt(c), 'variants': R.variants(c)})
    with open(os.path.join(OUT, 'test_cf.json'), 'w', encoding='utf-8') as f:
        json.dump(cf, f, ensure_ascii=False)
    return stats, len(cf)


if __name__ == '__main__':
    stats, n_cf = main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    print('sequences %d (train %d, validation %d), tokens %d, longest %d, dropped %d' % (stats['sequences'], stats['train'],
          stats['val'], stats['tokens'], max(t['maxLen'] for t in stats['tasks'].values()), stats['dropped']))
    for task, t in stats['tasks'].items():
        print('   %-6s %6d sequences  %8d tokens' % (task, t['n'], t['tokens']))
    print('vocabulary %d tokens (%d merges, %d sites), question frames %d' % (stats['vocab'], stats['merges'], stats['sites'], stats['frames']))
    print('held out for testing: parse %(parse)d, kag %(kag)d, rag %(rag)d' % stats['heldOut'] + ', altered facts %d' % n_cf)
    print('written to out/: tokenizer.json train.bin val.bin test.json test_cf.json datagen.json samples.txt')
    print('checksums (roadmap 2.2): ' + ', '.join('%s %s' % kv for kv in data_checksums().items()))
