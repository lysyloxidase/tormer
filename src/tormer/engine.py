"""TORmer, step 10: the engine. It joins all the parts into one pipeline:

    question -> entity linking -> the transformer reads the question into a logical form (inside a grammar)
                                  (or the grammar alone reads it: Engine(reader=...), roadmap 1.2)
      graph question:  solver -> facts -> the transformer words the answer -> the wording is checked     (KAG)
      text question:   vector database -> best passage -> the transformer picks the answering sentence   (RAG)

Run:  python -m tormer ask                                   ask questions in the terminal
      python -m tormer ask "How does insulin act on mTORC1?"  one question, with everything that led to the answer
      python -m tormer ask --reader both "..."                 who reads the question: model (the default), symbolic, both
      python -m tormer ask --complete "Rapamycin binds"       let the model continue a text
"""
import json
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import exp
from typing import Any, Literal, overload

from tormer.graph.graph import Graph, arrow
from tormer.knowledge.base import KB, Obj, Ref
from tormer.language.reader import SymbolicReader
from tormer.language.realizer import NEG_WORDS, POS_WORDS, Realizer
from tormer.language.text import INTENTS, Tokenizer, norm
from tormer.model import model as tm
from tormer.paths import OUT
from tormer.reasoning.rules import BY_WHAT, WHY, flat, wording_patterns
from tormer.reasoning.solver import LogicalForm, Plan, Solver, is_empty
from tormer.retrieval.retriever import Retriever
from tormer.retrieval.vectordb import STOP, Embedder, Hit, Record, VectorDB, records, stem


@dataclass(slots=True)
class Mention:
    """An entity named in a question: where (pos, len), in which words, and whether it was matched approximately
    (fuzzy, via the name it was matched to)."""
    id: str
    pos: int
    len: int
    surface: str
    fuzzy: bool
    via: str | None = None


@dataclass(slots=True)
class Reading:
    """The parser's reading of a question: the logical form, the lowest probability among the tokens it chose (conf),
    the probability of the intent (p_intent), the likeliest intents (alts), the chosen tokens (out), how sure the model
    was of each sign or direction (signs; IN, OUT and PERTURB) and, when a "by what" question was read differently
    from what the model alone preferred, that intent (by_what). Who read it (by): the model, the grammar alone, or
    nobody (no model, or no single frame of the grammar fits; the logical form is then a stand-in). What the grammar
    found, when the engine asked it (grammar): its logical forms, each with the frames that give it (ADR-008)."""
    lf: LogicalForm
    conf: float
    p_intent: float
    alts: list[tuple[str, float]]
    out: list[int]
    signs: dict[str, float] | None = None
    by_what: str | None = None
    by: str = 'model'
    grammar: list[tuple[LogicalForm, list[str]]] | None = None


@dataclass(slots=True)
class Check:
    """How the sentence of an answer was checked or chosen: whether it is shown as the model wrote it (ok), the verdict
    (status: match, paraphrase, rejected, template, overlap), why (detail), the planner's sentence (ref; graph answers)
    and, for a passage, the sentence the model alone picked (model_pick)."""
    ok: bool
    status: str
    detail: str
    ref: str | None = None
    model_pick: str | None = None


class Answer(Obj):
    """Everything Engine.answer found out about a question, for the report and the page. Which fields are set depends
    on the mode (KAG, RAG, DEFINE, OOD); the others read as None."""
    q: str
    ments: list[Mention]
    parse: Reading
    lf: LogicalForm                                      # the logical form that was answered
    broadened: bool                                      # both lists or both directions were given
    mode: str
    text: str
    notes: list[str]
    pre: list[str]                                       # KAG: notes before the model's sentence
    body: str                                            # KAG: the sentence shown (the model's or the planner's)
    post: list[str]                                      # KAG: notes after it
    plan: Plan
    raw: str                                             # KAG: the sentence the model wrote
    verify: Check
    support: list[Record]                                # KAG: the passages that state most of the facts
    hits: list[Hit]
    passage: Record                                      # RAG and DEFINE
    sentence: str                                        # RAG: the sentence that answers
    sources: list[Ref]
    t_parse: float
    t_generate: float
    t_total: float


# how many entities an intent needs
NEED = {'EFFECT': 2, 'YESNO': 2, 'SITE': 2, 'PERTURB': 1, 'OUT': 1, 'IN': 1, 'PARTS': 1, 'PARTOF': 1, 'SUBSTR': 1, 'KINASES': 1,
        'WHERE': 1, 'DIS': 1, 'DEFINE': 1, 'TEXT': 0, 'OOD': 0}
GRAPH_INTENTS = ('EFFECT', 'YESNO', 'PERTURB', 'OUT', 'IN', 'PARTS', 'PARTOF', 'SITE', 'SUBSTR', 'KINASES', 'WHERE', 'DIS')
NEG_INF = float('-inf')
split_sents = lambda t: [s for s in re.split(r'(?<=[.!?])\s+', t) if s]
cap = lambda s: s[0].upper() + s[1:]


def edit_dist(a: str, b: str, limit: int) -> int:
    """Edit distance with swaps of neighbours (Damerau-Levenshtein); gives up above the limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev, pp = list(range(len(b) + 1)), None
    for i in range(1, len(a) + 1):
        cur = [i]
        for j in range(1, len(b) + 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if pp and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, pp[j - 2] + 1)
            cur.append(v)
        if min(cur) > limit:
            return limit + 1
        pp, prev = prev, cur
    return prev[-1]


def sign_seq(text: str) -> str:
    """What a sentence claims about signs: Y/N for a leading yes/no, then + or - for every signed verb, in order."""
    first = re.match(r'(yes|no)\b', text, re.I)
    return ('' if not first else first.group(1)[0].upper()) + ''.join('+' if w in POS_WORDS else '-' if w in NEG_WORDS else ''
                                                                    for w in re.findall('[a-z]+', text.lower()))


class Engine:
    """The pipeline described at the top of this module. Each threshold and switch below has a decision record that
    says why it is there and what it was measured to do (docs/adr/):
        min_conf      a reading less sure than this is answered from the text            003-reading.md
        sign_sure     a sign or direction less sure than this gives both of them         005-reading-rules.md
        why_text      a question that asks why is answered from the text (step 17)       005-reading-rules.md
        wording       the grammar's phrases decide the direction (step 18)               005-reading-rules.md
        by_what       "by what" questions read only as regulators, kinases or text (18)  005-reading-rules.md
        boost         search bonus for shared entities and closeness in the graph        006-search.md
        card_penalty  search penalty for entity cards (step 14)                          006-search.md
        learned       the trained search as a third ranking (step 16)                    006-search.md
        reader        who reads the question: model, symbolic (the grammar) or both      008-symbolic-reader.md
        check         a model sentence that fails the plan check is replaced (ablation)  009-ablations.md
        graph         answers from the knowledge graph (off: text passages only)         009-ablations.md
        text          answers from the text passages (off: the graph only)               009-ablations.md
    The check of the model's sentences and the rule that picks a passage's sentence: 004-checked-sentences.md."""

    def __init__(self, model: tm.Model | None = None, tok_def: dict[str, Any] | None = None, kb: type[KB] = KB, min_conf: float = 0.5,
                 sign_sure: float = 0.7, boost: tuple[float, float] = (0.001, 0.002), card_penalty: float = 0.001,
                 learned: bool = True, why_text: bool = True, wording: bool = True, by_what: bool = True,
                 reader: str = 'model', check: bool = True, graph: bool = True, text: bool = True) -> None:
        if reader not in ('model', 'symbolic', 'both'):
            raise ValueError('reader must be model, symbolic or both, not %r' % reader)
        if tok_def is None:
            with open(os.path.join(OUT, 'tokenizer.json'), encoding='utf-8') as f:
                tok_def = json.load(f)
        self.kb, self.model, self.min_conf, self.sign_sure, self.boost = kb, model, min_conf, sign_sure, boost
        self.card_penalty, self.why_text = card_penalty, why_text
        self.wording, self.by_what = wording_patterns() if wording else [], by_what
        self.tok = Tokenizer(kb, tok_def)
        self.lex, self.S = self.tok.lex, self.tok.S
        self.reader, self.symbolic = reader, SymbolicReader(kb, self.lex) if reader != 'model' else None
        self.check, self.graph, self.text = check, graph, text
        self.G = Graph(kb)
        self.solver, self.real = Solver(self.G), Realizer(kb)
        self.refs = {r.key: r for r in kb.refs}
        self.max_len = model.C if model else 128
        # --- the vector database: passages and entity cards ---
        recs = records(kb)
        self.emb = Embedder(self.lex, self.tok, model)
        self.emb.fit([r.itext or r.text for r in recs])
        self.vdb = VectorDB(self.emb)
        for r in recs:
            r.ents = list(dict.fromkeys(v for k, v, _, _ in self.lex.segment(r.text) if k == 'ent'))
            self.vdb.add(r)
        self.vdb.learned = Retriever.load(self.tok, recs) if learned else None    # step 16: out/retriever.json, if trained
        self.rec_by_id = {r.id: r for r in recs}
        # --- cross index graph <-> text: a relation is "supported" by a passage in which one sentence names both entities ---
        self.edge_chunks: dict[int, list[str]] = {}              # relation -> passages
        self.chunk_edges: dict[str, list[int]] = {}              # passage -> relations
        for r in recs:
            es: dict[int, int] = {}
            for s in split_sents(r.text):
                named = {v for k, v, _, _ in self.lex.segment(s) if k == 'ent'}
                es.update((e.i, 1) for e in self.G.edges if e.s in named and e.o in named)
            self.chunk_edges[r.id] = list(es)
            for i in es:
                self.edge_chunks.setdefault(i, []).append(r.id)
        # --- words of the corpus (never "corrected" into entities) and the names used for approximate matching ---
        self.corpus_words = {norm(v) for r in recs for k, v, _, _ in self.lex.segment(r.text) if k == 'word'}
        self.fuzzy_keys = [k for k in self.lex.map if len(k) >= 5 and not re.search(r'\s', k)]
        # --- entity tokens inside fixed phrases ("at the lysosomal surface") are always allowed in answers ---
        fixed = list(kb.mech.values()) + [e.lp for e in kb.entities if e.lp]
        self.always = {i for ph in fixed for i in self.tok.encode(ph) if self.tok.is_ent(i)}

    @classmethod
    def load(cls, path: str | None = None, **kw: Any) -> 'Engine':
        """Engine with the trained model from out/model.json (or without a model when the file is missing)."""
        path = path or os.path.join(OUT, 'model.json')
        if not os.path.exists(path):
            return cls(None, **kw)
        cfg, P, _ = tm.load(path)
        return cls(tm.Model(cfg, P), **kw)

    # ---------- 1. entity linking ----------
    def fuzzy(self, w: str) -> tuple[str, str] | None:
        """A word that is not in the corpus may be an inflected or misspelt entity name: the name with an ending ("insulins"),
        or, for words of seven letters and more, one edit away with the same first letter ("rapamycine"). ADR-003."""
        if len(w) < 5 or w in self.corpus_words or w in STOP:
            return None
        best: tuple[str, str] | None = None
        bd: float = 99
        tie = False
        for k in self.fuzzy_keys:
            cp = 0
            while cp < len(w) and cp < len(k) and w[cp] == k[cp]:
                cp += 1
            if cp >= 5 and cp == min(len(w), len(k)) and abs(len(w) - len(k)) <= 3:      # one is a prefix of the other
                d = 0.5 + 0.1 * abs(len(w) - len(k))
            else:
                d = edit_dist(w, k, 1) if len(w) >= 7 and w[0] == k[0] else 9
            if d > 1:
                continue
            m = self.lex.map[k][0]
            if d < bd:
                bd, best, tie = d, (m['id'], k), False
            elif d == bd and best and best[0] != m['id']:
                tie = True
        return None if tie else best

    def link(self, q: str) -> list[Mention]:
        """The entities a question mentions: exact names and synonyms, plus approximate matches."""
        ments: list[Mention] = []
        for kind, v, pos, n in self.lex.segment(q, True):
            if kind == 'ent':
                ments.append(Mention(id=v, pos=pos, len=n, surface=q[pos:pos + n], fuzzy=False))
            elif kind == 'word':
                m = self.fuzzy(norm(v))
                if m:
                    ments.append(Mention(id=m[0], pos=pos, len=n, surface=v, fuzzy=True, via=m[1]))
        return ments

    def encode_question(self, q: str, ments: list[Mention]) -> list[int]:
        """The question as tokens; approximate matches become entity tokens too."""
        s, at = '', 0
        for m in ments:
            if m.fuzzy:
                s += q[at:m.pos] + '⟦E:%s⟧' % m.id
                at = m.pos + m.len
        return self.tok.encode_marked(s + q[at:], True)

    # ---------- 2. semantic parsing: the transformer writes the logical form, token by token, inside a grammar ----------
    def direction_words(self, q: str, ments: list[Mention], x: str) -> dict[int, str]:
        """The directions that the grammar's perturbation phrases give to entity x in question q, and the phrases."""
        text = q
        for k, m in sorted(enumerate(ments), key=lambda t: -t[1].pos):
            text = text[:m.pos] + ' §%d§ ' % k + text[m.pos + m.len:]
        text = flat(text)
        found: dict[int, str] = {}
        for rx, d, states_only, phrase in self.wording:
            if states_only and self.G.nodes[x].t != 'state':
                continue
            for mt in rx.finditer(text):
                if ments[int(mt.group('x'))].id == x:
                    found.setdefault(d, phrase)
        return found

    def parse(self, q_ids: list[int], ments: list[Mention], q: str | None = None) -> Reading:
        """At every step only tokens that the grammar allows can be chosen: an intent first, then its arguments. Entity
        arguments must be entities that the question mentions. The probability the unconstrained model gave to each chosen
        token is kept; a low value means the model wanted to say something the grammar forbids, or was unsure. ADR-003;
        the rules of step 18 inside it (wording, by what): ADR-005."""
        tok, S, m = self.tok, self.S, self.model
        assert m is not None                                     # reading a question needs the model
        ents = list(dict.fromkeys(x.id for x in ments))
        kind = lambda i: self.G.nodes[i].t
        st, scores = m.read([S['<parse>']] + q_ids[:self.max_len - 12] + [S['<lf>']])
        probs: list[float] = []
        out: list[int] = []
        last: list[tuple[float, int]] = []
        signs: dict[str, float] | None = None

        def pick(allowed: Sequence[int]) -> list[tuple[float, int]]:
            assert scores is not None
            mx = max(scores)
            z = sum(exp(v - mx) for v in scores)
            return sorted(((exp(scores[i] - mx) / z, i) for i in allowed), key=lambda t: -t[0])

        @overload
        def take(allowed: list[int], optional: Literal[False] = False) -> int: ...

        @overload
        def take(allowed: list[int], optional: Literal[True]) -> int | None: ...

        def take(allowed: list[int], optional: bool = False) -> int | None:
            nonlocal scores
            last[:] = pick(allowed + ([S['<eos>']] if optional else []))      # the options of this step, best first
            p, i = last[0]
            if i == S['<eos>']:
                return None
            probs.append(p)
            out.append(i)
            scores = m.step(i, st)
            return i

        feasible = [it for it in INTENTS if NEED[it] <= len(ents) and not (it == 'OOD' and ents)
                    and not (it == 'DIS' and not any(kind(e) == 'disease' for e in ents))]
        by_what = None
        if q and self.by_what and BY_WHAT.match(flat(q)):
            # step 18: "By what is Y activated?" can only be a list of regulators, the kinases of Y, or a text question
            allowed = [it for it in feasible if it in ('IN', 'KINASES', 'TEXT')]
            if allowed:
                by_what = tok.vocab[pick([S['I:' + it] for it in feasible])[0][1]][2:]   # what the model alone preferred
                feasible = allowed
        ranked = pick([S['I:' + it] for it in feasible])
        total = sum(p for p, _ in ranked) or 1.0
        alts = [(tok.vocab[i][2:], p / total) for p, i in ranked[:4]]
        intent = tok.vocab[take([i for _, i in ranked[:1]])][2:]
        # with "by what" the wording has ruled out the other readings, so the certainty is counted among those left
        lf, p_intent = LogicalForm(intent=intent), (alts[0][1] if by_what else probs[0])
        ent = lambda pool: tok.ent_id(take([tok.id['E:' + e] for e in pool]))
        sign = {S['<+>']: 1, S['<->']: -1, S['<0>']: 0}
        if NEED[intent] >= 1:
            pool = ents
            if intent == 'DIS':
                pool = [e for e in ents if kind(e) == 'disease']
            elif intent in ('WHERE', 'PERTURB'):
                pool = [e for e in ents if kind(e) != 'compartment'] or ents
            a = ent(pool)
            rest = [e for e in ents if e != a]
            if intent in ('EFFECT', 'SITE'):
                lf.x, lf.y = a, ent(rest)
            elif intent == 'YESNO':
                lf.x, lf.claim = a, sign[take([S['<+>'], S['<->'], S['<0>']])]
                lf.y = ent(rest)
            elif intent == 'PERTURB':
                signs = {tok.vocab[i]: p for p, i in pick([S['<up>'], S['<down>']])}   # how sure the model was
                found = self.direction_words(q, ments, a) if q and self.wording else {}
                if len(found) == 1:                     # step 18: the wording decides ("X is missing": down)
                    d, wording = next(iter(found.items()))
                    take([S['<up>'] if d > 0 else S['<down>']])
                    lf.x, lf.dir, lf.wording = a, d, wording
                else:
                    lf.x, lf.dir = a, 1 if take([S['<up>'], S['<down>']]) == S['<up>'] else -1
                y = take([tok.id['E:' + e] for e in rest], optional=True) if rest else None
                if y is not None:
                    lf.y = tok.ent_id(y)
            elif intent == 'OUT':
                lf.x, s = a, take([S['<+>'], S['<->']], optional=True)
                lf.filter, signs = 0 if s is None else sign[s], {tok.vocab[i]: p for p, i in last}
            elif intent == 'IN':
                lf.y, lf.filter = a, 0
                s = take([S['<+>'], S['<->'], S['<drug>']], optional=True)
                signs = {tok.vocab[i]: p for p, i in last}          # how sure the model was of each sign
                if s is not None and s != S['<drug>']:
                    lf.filter, s = sign[s], take([S['<drug>']], optional=True)
                if s == S['<drug>']:
                    lf.type = 'drug'
            elif intent == 'KINASES':
                lf.y = a
            else:
                lf.x = a
        return Reading(lf=lf, conf=min(probs), p_intent=p_intent, alts=alts, out=out, signs=signs,
                       by_what=by_what if by_what != intent else None)

    def read(self, q: str, ments: list[Mention], q_ids: list[int]) -> Reading:
        """Reads a question with the reader that the switch names (ADR-008): the model; the grammar alone; or both, the
        grammar when exactly one logical form fits and the model otherwise."""
        if self.reader != 'model' and self.symbolic is None:
            self.symbolic = SymbolicReader(self.kb, self.lex)
        found = self.symbolic.read(q, [(m.pos, m.len, m.id, m.fuzzy) for m in ments]) if self.reader != 'model' and self.symbolic else None
        if found is not None and len(found) == 1:
            lf = found[0][0]
            return Reading(lf=lf, conf=1.0, p_intent=1.0, alts=[(lf.intent, 1.0)], out=[], signs=self.sure_signs(lf),
                           by='grammar', grammar=found)
        if self.model and self.reader != 'symbolic':
            r = self.parse(q_ids, ments, q)
            r.grammar = found
            return r
        stand_in = LogicalForm(intent='DEFINE', x=ments[0].id) if ments and self.reader == 'model' else LogicalForm(intent='TEXT')
        alts = [(lf.intent, 1 / len(found)) for lf, _ in found] if found else []
        return Reading(lf=stand_in, conf=0, p_intent=0, alts=alts, out=[], by='nobody', grammar=found)

    @staticmethod
    def sure_signs(lf: LogicalForm) -> dict[str, float] | None:
        """The signs of a reading that nobody doubts (the grammar's), in the form the model's signs have."""
        if lf.intent == 'PERTURB':
            return {'<up>': float(lf.dir > 0), '<down>': float(lf.dir < 0)}
        if lf.intent in ('IN', 'OUT'):
            return {'<+>': float(lf.filter == 1), '<->': float(lf.filter == -1)}
        return None

    def sign_text(self, lf: LogicalForm, signs: dict[str, float]) -> str:
        """The two readings the model weighed: two lists (IN, OUT) or two directions (PERTURB), with their probabilities."""
        if lf.intent == 'PERTURB':
            return 'up %d%%, down %d%%' % (round(100 * signs['<up>']), round(100 * signs['<down>']))
        a, b = round(100 * signs.get('<+>', 0)), round(100 * signs.get('<->', 0))
        return ('activators %d%%, inhibitors %d%%' if lf.intent == 'IN' else 'what it activates %d%%, what it inhibits %d%%') % (a, b)

    def lf_text(self, lf: LogicalForm) -> str:
        L = lambda i: self.G.nodes[i].l if i else ''
        it, x, y = lf.intent, L(lf.x), L(lf.y)
        return {'EFFECT': 'effect(%s on %s)' % (x, y),
                'YESNO': 'is-it-true(%s %s %s)' % (x, {1: 'activates', -1: 'inhibits'}.get(lf.claim, 'acts on'), y),
                'PERTURB': 'perturb(%s %s%s)' % (x, 'up' if (lf.dir or 0) > 0 else 'down', ', read out ' + y if lf.y else ''),
                'OUT': '%s(%s)' % ({1: 'activated-by', -1: 'inhibited-by'}.get(lf.filter, 'targets-of'), x),
                'IN': '%s%s-of(%s)' % ('drug-' if lf.type == 'drug' else '', {1: 'activators', -1: 'inhibitors'}.get(lf.filter, 'regulators'), y),
                'PARTS': 'components-of(%s)' % x, 'PARTOF': 'complex-of(%s)' % x, 'SITE': 'phosphosite(%s on %s)' % (x, y),
                'SUBSTR': 'substrates-of(%s)' % x, 'KINASES': 'kinases-of(%s)' % y, 'WHERE': 'location-of(%s)' % x,
                'DIS': 'disease(%s)' % x, 'DEFINE': 'define(%s)' % x, 'TEXT': 'look-up-in-text', 'OOD': 'out-of-scope'}[it]

    # ---------- 3. wording an answer plan: entities and phosphosites may only come from the prompt ----------
    def mask_for(self, prompt_ids: list[int]) -> Callable[[list[float], list[int]], None]:
        tok, S = self.tok, self.S
        allow = self.always | {i for i in prompt_ids if tok.is_ent(i) or tok.is_site(i)}
        banned = [v for v in range(tok.n_special) if v not in (S['<cap>'], S['<eos>'])]
        banned += [v for v in range(tok.ent_lo, tok.site_hi) if v not in allow]

        def mask(scores: list[float], out: list[int]) -> None:
            for v in banned:
                scores[v] = NEG_INF
        return mask

    def signature(self, ids: Sequence[int]) -> str:
        """What an answer claims, stripped of wording: the entities and sites in order, and the sequence of signed verbs."""
        return ','.join(str(i) for i in ids if self.tok.is_ent(i) or self.tok.is_site(i)) + '|' + sign_seq(self.tok.decode(ids))

    def verify_kag(self, gen: list[int], plan: Plan) -> Check:
        """The model's sentence passes if it equals one of the planner's, or carries the same entities, sites and signs in
        the same order; otherwise the planner's sentence is shown. ADR-004."""
        variants = [self.tok.encode_marked(v) for v in self.real.variants(plan)]
        ref = self.tok.decode(variants[0])
        if gen in variants:
            return Check(ok=True, status='match', detail="the model's sentence equals the planner's", ref=ref)
        if self.signature(gen) in [self.signature(v) for v in variants]:
            return Check(ok=True, status='paraphrase', detail='different wording, same entities, sites and signs in the same order', ref=ref)
        return Check(ok=False, status='rejected', ref=ref,
                     detail="the model's sentence did not carry the facts of the plan; the planner's sentence is shown instead")

    # ---------- 4. reading a passage: which sentence answers the question? ----------
    def choose_sentence(self, prompt_ids: list[int], sents: list[str]) -> tuple[int, float]:
        """The transformer's own choice. It may only write one of the passage's sentences: decoding runs inside a prefix
        tree of the candidates, the model decides at every branching point, and as soon as one candidate is left the
        choice is made. Returns (index of the sentence, probability the model gave it)."""
        cands = [self.tok.encode(s) for s in sents]
        assert self.model is not None
        st, scores = self.model.read(prompt_ids)
        alive, n, conf = list(range(len(cands))), 0, 1.0
        while len(alive) > 1 and st['n'] < self.model.C:
            options: dict[int, list[int]] = {}
            for i in alive:
                options.setdefault(cands[i][n] if n < len(cands[i]) else self.S['<eos>'], []).append(i)
            if len(options) > 1:
                assert scores is not None
                mx = max(scores)
                z = sum(exp(v - mx) for v in scores)
                nxt = max(options, key=scores.__getitem__)
                conf *= exp(scores[nxt] - mx) / z
            else:
                nxt = next(iter(options))
            alive, n = options[nxt], n + 1
            if nxt == self.S['<eos>']:
                break
            if len(alive) > 1:
                scores = self.model.step(nxt, st)
        return alive[0], conf

    def overlap(self, sents: list[str], q: str) -> list[int]:
        """For every sentence: the number of word stems it shares with the question, plus two for every shared entity."""
        words, ents = self.emb.terms(q, True)
        qw, qe = {stem(w) for w in words}, set(ents)
        return [sum(stem(w) in qw for w in self.emb.terms(s)[0]) + 2 * sum(e in qe for e in self.emb.terms(s)[1]) for s in sents]

    def pick_sentence(self, sents: list[str], q: str, prompt: list[int]) -> tuple[int, Check]:
        """The answering sentence of a passage: the one that shares most with the question (the first one on a tie).
        This simple rule was measured to read better than the small transformer, so the rule decides; the model's own
        choice is computed too and reported next to it. Returns (index, how it was chosen). ADR-004."""
        score = self.overlap(sents, q)
        i = score.index(max(score))
        how = Check(ok=True, status='overlap', detail='this sentence of the passage shares most words and entities with the question')
        if self.model and len(sents) > 1 and len(prompt) < self.max_len - 2:
            j, conf = self.choose_sentence(prompt, sents)
            how.detail += '; the model on its own picked %s (probability %d%%)' % ('the same sentence' if j == i else 'another one', round(conf * 100))
            how.model_pick = sents[j]
        return i, how

    # ---------- 5. retrieval: vector index + BM25, then two graph-aware boosts (ADR-006) ----------
    def retrieve(self, q: str, ments: list[Mention], k: int = 5) -> list[Hit]:
        seeds = list(dict.fromkeys(m.id for m in ments))
        ppr = self.G.ppr(seeds) if seeds else None
        hits = self.vdb.search(q, 12)
        for h in hits:
            h.overlap = sum(e in seeds for e in h.rec.ents)
            h.graph = sum(ppr.get(e, 0) for e in h.rec.ents) / (len(h.rec.ents) or 1) ** 0.5 if ppr else 0
            h.final = h.rrf + self.boost[0] * h.overlap ** 2 + self.boost[1] * h.graph      # rank fusion + shared entities + closeness in the graph
            if h.rec.kind == 'card':
                h.final -= self.card_penalty     # a card is short and names its entity, so it wins too often; a question
                                                 # that wants a definition is answered from the card anyway (DEFINE)
        return sorted(hits, key=lambda h: -h.final)[:k]

    def sources_for(self, keys: Iterable[str]) -> list[Ref]:
        return [self.refs[k] for k in dict.fromkeys(keys) if k in self.refs]

    # ---------- 6. the whole pipeline ----------
    def answer(self, question: str) -> Answer:
        t0, tok, S = time.time(), self.tok, self.S
        q = re.sub(r'\s+', ' ', re.sub('[⟦⟧]', ' ', str(question))).strip()[:400]
        ments = self.link(q)
        q_ids = self.encode_question(q, ments)
        r = Answer(q=q, ments=ments, notes=[], pre=[], post=[], sources=[], hits=[])
        r.parse = self.read(q, ments, q_ids)
        lf, found = r.parse.lf, r.parse.grammar
        if found is not None and len(found) != 1:        # the grammar alone could not read it (ADR-008)
            ways = '; '.join(self.lf_text(g) for g, _ in found)
            r.notes.append(('No frame of the grammar fits the question' if not found else
                            'The grammar reads the question in %d ways (%s)' % (len(found), ways)) +
                           (', so the answer is taken from the text passages.' if r.parse.by == 'nobody' else ', so the model read it.'))
        r.t_parse = time.time() - t0
        if self.model and lf.intent not in ('TEXT', 'OOD') and r.parse.p_intent < self.min_conf:      # ADR-003
            r.notes.append('The reading of the question was uncertain (%d%% for "%s"), so the answer is taken from the text passages '
                           'instead of the graph.' % (round(r.parse.p_intent * 100), self.lf_text(lf)))
            lf = LogicalForm(intent='TEXT')
        if self.why_text and lf.intent not in ('TEXT', 'OOD') and WHY.search(q):
            # Step 17: in the training data every question that asks "why" is a question for the text, but on a long one
            # with a perturbation in it the model does not always see that. The graph says what happens; why it happens
            # is in the passages. ADR-005.
            r.notes.append('A question that asks why is answered from the text passages (the %s read it as "%s").'
                           % ('grammar' if r.parse.by == 'grammar' else 'model', self.lf_text(lf)))
            lf = LogicalForm(intent='TEXT')
        signs = r.parse.signs or {}                      # how sure the model was of the sign or the direction
        if lf.intent in ('IN', 'OUT') and lf.filter and signs['<+>' if lf.filter > 0 else '<->'] < self.sign_sure:
            # "What activates Y?" and "What inhibits Y?" differ in one word; when the model was not sure which one it read,
            # both lists are given: a wider answer is better than the opposite one (fix A, ADR-005)
            lf, r.broadened = LogicalForm(lf, filter=0), True
        if r.parse.by_what:
            r.notes.append('A question that starts with "by what", "by which" or "by whom" asks for the regulators of '
                           'something (or for the text); the model alone preferred "%s".' % r.parse.by_what.lower())
        if lf.intent == 'PERTURB' and lf.wording:
            model_dir = 1 if signs['<up>'] >= signs['<down>'] else -1
            if model_dir != lf.dir:
                r.notes.append('The direction comes from the wording ("%s"): the model alone read the opposite (%s).'
                               % (lf.wording, self.sign_text(lf, signs)))
        elif lf.intent == 'PERTURB' and signs['<up>' if lf.dir > 0 else '<down>'] < self.sign_sure:
            r.broadened = True                           # the same for "X is activated" and "X is inhibited": both directions
                                                         # (fix C, ADR-005)
        if lf.intent in GRAPH_INTENTS and not self.graph:
            r.notes.append('Answers from the knowledge graph are switched off, so the text passages are searched.')
        elif lf.intent in GRAPH_INTENTS:
            plan = self.solver.solve(lf)
            if r.broadened:
                plan = self.both_ways(r, lf, plan) if lf.intent == 'PERTURB' else self.both_lists(r, lf, plan)
            if not is_empty(plan):
                return self.answer_kag(r, lf, plan, t0)
            r.notes.append('The knowledge graph holds nothing for this reading of the question (%s), so the text passages are '
                           'searched instead.' % self.lf_text(lf))
        r.hits = self.retrieve(q, ments, 5)
        top = r.hits[0] if r.hits else None
        r.lf = lf
        if lf.intent == 'DEFINE':
            e = self.G.nodes[lf.x]
            r.mode, r.passage = 'DEFINE', self.rec_by_id['card:' + lf.x]
            r.text = '%s (%s). %s' % (cap(e.l) if e.c else e.l, e.k, e.d)
            r.sources = self.sources_for([k for i in self.chunk_edges.get(r.passage.id, []) for k in self.G.edges[i].refs][:8])
        elif (not top or top.vec < 0.25) and (lf.intent == 'OOD' or not ments) or (lf.intent == 'OOD' and not ments):  # ADR-003
            r.mode = 'OOD'
            r.text = ('This system only answers questions about the mTOR pathway. The question names no element of the pathway, '
                      'and nothing close to it was found in the text passages.')
        elif not self.text:
            r.mode = 'NONE'
            r.text = 'The knowledge graph holds no answer to this question, and answers from the text passages are switched off.'
        else:
            assert top is not None                               # the search always finds something
            r.mode, r.passage = 'RAG', top.rec
            card = top.rec.kind == 'card'
            sents = split_sents(top.rec.text[top.rec.text.index(': ') + 2:] if card else top.rec.text)
            prompt = [S['<rag>']] + tok.encode(top.rec.text) + [S['<q>']] + q_ids[:32] + [S['<a>']]
            t1 = time.time()
            i, r.verify = self.pick_sentence(sents, q, prompt)
            r.t_generate = time.time() - t1
            r.sentence = sents[i]
            r.text = ' '.join(sents) if card else sents[i]         # an entity card is short: show all of it
            keys = [k for j in self.chunk_edges.get(top.rec.id, []) for k in self.G.edges[j].refs][:8] if card else top.rec.refs
            r.sources = self.sources_for(keys)
        r.t_total = time.time() - t0
        return r

    def both_lists(self, r: Answer, lf: LogicalForm, plan: Plan) -> Plan:
        """A list question whose sign the model was not sure of: both lists, each as long as it is on its own (the plan
        for all regulators together keeps only the six strongest of both kinds), and a note that says so."""
        key = 'y' if lf.intent == 'IN' else 'x'
        halves = [self.solver.solve(LogicalForm(lf, filter=f)) for f in (1, -1)]
        if all(h[key] == plan[key] for h in halves):
            plan.facts = [e for h in halves for e in h.facts or []]
            plan.used = list(dict.fromkeys(e.i for e in plan.facts + (plan.extra or [])))
        kinds = ('activators', 'inhibitors') if lf.intent == 'IN' else ('what it activates', 'what it inhibits')
        found = [k for k, h in zip(kinds, halves) if h.facts]
        asks = ('for the activators or the inhibitors of %s' if lf.intent == 'IN' else 'what %s activates or what it inhibits') % self.G.nodes[lf[key]].l
        r.notes.append('The model was not sure whether the question asks %s (%s), so both were looked up%s.'
                       % (asks, self.sign_text(lf, r.parse.signs or {}), '; the graph holds only ' + ('the ' if lf.intent == 'IN' else '') + found[0]
                          if len(found) == 1 else ''))
        return plan

    def both_ways(self, r: Answer, lf: LogicalForm, plan: Plan) -> Plan:
        """A perturbation whose direction the model was not sure of: what raising X does, and what lowering it does."""
        plan.twin = self.solver.solve(LogicalForm(lf, dir=-lf.dir))
        r.notes.append('The model was not sure whether the question is about raising or lowering %s (%s), so both are described.'
                       % (self.G.nodes[lf.x].l, self.sign_text(lf, r.parse.signs or {})))
        return plan

    def answer_kag(self, r: Answer, lf: LogicalForm, plan: Plan, t0: float) -> Answer:
        tok = self.tok
        r.mode, r.lf, r.plan = 'KAG', lf, plan
        r.pre, r.post = self.real.notes(plan)
        prompt = tok.encode_marked(self.real.prompt(plan))
        reference = self.real.plain(self.real.answer(plan, 0))
        if plan.twin and not is_empty(plan.twin):       # both directions: raising first, then lowering
            up, down = (plan, plan.twin) if lf.dir > 0 else (plan.twin, plan)
            reference = self.real.plain(self.real.answer(up, 0)) + ' ' + self.real.plain(self.real.answer(down, 0))
        t1 = time.time()
        if self.model and len(prompt) <= self.max_len - 24 and not r.broadened:
            gen = self.model.generate(prompt, self.S['<eos>'], max_new=max(8, min(110, self.max_len - len(prompt))), mask=self.mask_for(prompt))
            r.raw = tok.decode(gen)
            r.verify = self.verify_kag(gen, plan)
            assert r.verify.ref is not None                  # a graph answer's check holds the planner's sentence
            r.body = r.raw if r.verify.ok or not self.check else r.verify.ref
            if not r.verify.ok and not self.check:
                r.notes.append("The plan check is switched off, so the model's sentence is shown although the check rejected it.")
        else:
            why = ('no model: the planner wrote the sentence' if not self.model else
                   'the engine gave both %s, so the planner wrote the sentence' % ('directions' if lf.intent == 'PERTURB' else 'lists')
                   if r.broadened else 'the facts did not fit into the context window, so the planner wrote the sentence')
            r.verify, r.body = Check(ok=False, status='template', detail=why, ref=reference), reference
        r.t_generate = time.time() - t1
        r.text = ' '.join(r.pre + [r.body] + r.post)
        used = list(dict.fromkeys(plan.used + [e.i for e in (plan.opp.edges if plan.opp else [])] + (plan.twin.used if plan.twin else [])))
        r.sources = self.sources_for([k for i in used for k in self.G.edges[i].refs])
        cover: dict[str, int] = {}
        for i in plan.used:
            for c in self.edge_chunks.get(i, []):
                cover[c] = cover.get(c, 0) + 1
        r.support = [self.rec_by_id[c] for c, _ in sorted(cover.items(), key=lambda t: -t[1])[:3]]
        r.t_total = time.time() - t0
        return r

    def complete(self, prefix: str, temperature: float = 0.7, max_new: int = 40, seed: int = 1) -> str:
        """Plain language modelling: the model continues a text about the pathway."""
        from tormer.knowledge.base import Rng
        assert self.model is not None
        ids = [self.S['<lm>']] + self.tok.encode(prefix, True)
        ban = [v for v in range(self.tok.n_special) if v not in (self.S['<cap>'], self.S['<eos>'])]

        def mask(scores: list[float], out: list[int]) -> None:
            for v in ban:
                scores[v] = NEG_INF
        return self.tok.decode(ids[1:] + self.model.generate(ids, self.S['<eos>'], max_new, mask, temperature, Rng(seed)))

    def source_line(self, s: Ref) -> str:
        """One source as text. Papers of which only the abstract or the title was read are marked."""
        mark = '' if s.read.startswith('full text') else ' (not read in full)'
        return '%s %d, %s%s. %s. https://doi.org/%s' % (s.first, s.year, s.journal, mark, s.title, s.doi)

    def report(self, r: Answer) -> str:
        """The answer with everything that led to it, as plain text."""
        lines = ['Q: ' + r.q, 'A: ' + r.text, '']
        if r.ments:
            lines.append('entities:  ' + ', '.join('%s%s' % (self.G.nodes[m.id].l, ' (from "%s")' % m.surface if m.fuzzy else '') for m in r.ments))
        if r.parse.by == 'grammar' and r.parse.grammar:
            lines.append('reading:   %s   (by the grammar: "%s")' % (self.lf_text(r.parse.lf), r.parse.grammar[0][1][0]))
        elif self.model and r.parse.by == 'model':
            lines.append('reading:   %s   (%d%% sure; %s)' % (self.lf_text(r.parse.lf), round(r.parse.p_intent * 100),
                         ', '.join('%s %d%%' % (it, round(p * 100)) for it, p in r.parse.alts[:3])))
            if r.parse.signs:
                lines.append(('direction: ' if r.parse.lf.intent == 'PERTURB' else 'sign:      ') + self.sign_text(r.parse.lf, r.parse.signs))
        lines.append('mode:      ' + {'KAG': 'knowledge graph', 'RAG': 'text passages', 'DEFINE': 'entity card', 'OOD': 'out of scope',
                                     'NONE': 'no answer'}[r.mode])
        if r.mode == 'KAG':
            for e in r.plan.facts:
                lines.append('fact:      %s%s   [%s]' % (arrow([e], self.G.nodes), ' at ' + e.site if e.site else '', ', '.join(e.refs)))
        if r.passage:
            lines.append('passage:   [%s] %s' % (r.passage.id, r.passage.text))
        if r.verify:
            lines.append('check:     %s: %s' % (r.verify.status, r.verify.detail))
            if r.raw and not r.verify.ok:
                lines.append('           the model wrote: ' + r.raw)
        lines += ['note:      ' + n for n in r.notes]
        lines += ['source:    ' + self.source_line(s) for s in r.sources[:6]]
        if len(r.sources) > 6:
            lines.append('           ... and %d more sources' % (len(r.sources) - 6))
        lines.append('time:      %.0f ms' % (1000 * r.t_total))
        return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    kw = {}
    if args[:1] == ['--reader'] and len(args) > 1:       # python -m tormer ask --reader symbolic "question"
        kw['reader'], args = args[1], args[2:]
    eng = Engine.load(**kw)
    if not eng.model:
        print('(no trained model in out/model.json yet: templates and word overlap answer)\n')
    if args[:1] == ['--complete']:                       # python -m tormer ask --complete "Rapamycin binds"
        for seed in (1, 2, 3):
            print(eng.complete(' '.join(args[1:]), seed=seed))
    elif args:                                           # python -m tormer ask "question" "another question"
        for q in args:
            print(eng.report(eng.answer(q)) + '\n')
    else:                                                # python -m tormer ask   -> ask questions until an empty line
        print('Ask about the mTOR pathway (an empty line ends).')
        while True:
            try:
                q = input('\n> ').strip()
            except EOFError:
                break
            if not q:
                break
            print(eng.report(eng.answer(q)))
