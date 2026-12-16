"""TORmer, roadmap 1.1: the independent benchmark and its scorer.

bench/questions.json holds 160 questions written from two review papers (bench/README.md says how). Each one has key
facts that a right answer must state, its kind (graph, text or outside the knowledge base), a difficulty and its
part (dev or test). This script answers every question with the engine and scores the answers:

  correctness   graph and text questions: every key fact is stated, the yes or no is right, no wrong fact is stated
  faithfulness  every claim of an answer (two entities joined by a signed verb) is supported by the knowledge base
  abstention    questions outside the knowledge base: the answer says that the knowledge base does not hold it

Run:  python bench/score.py               counts for both parts, and each development question in detail
      python bench/score.py --reveal      the test questions in detail too: once, at the very end (rule 3 of ROADMAP.md)
      python bench/score.py --reader both who reads the questions: model (the default), symbolic or both (roadmap 1.2)
"""
import hashlib
import json
import os
import re
import sys

from tormer.engine import Engine
from tormer.graph.graph import Graph
from tormer.knowledge.base import KB
from tormer.language.text import Lexicon

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = 'a6818d8010d93f0aff348b3d5a846142e8cf4ea9eef23c8253ffb1889da9176b'    # SHA-256 of questions.json
POS = r'activat\w*|promot\w*|increas\w*|rais\w*|enhanc\w*|stimulat\w*|induc\w*|boost\w*|upregulat\w*|driv\w*|' \
      r'lead\w* to|led to|caus\w*|trigger\w*|extend\w*|hyperactiv\w*|overactiv\w*|favou?r\w*|support\w*'
NEG = r'inhibit\w*|suppress\w*|reduc\w*|decreas\w*|lower\w*|block\w*|repress\w*|prevent\w*|impair\w*|' \
      r'downregulat\w*|dampen\w*|blunt\w*|restrain\w*|shorten\w*|antagoni\w*|inactiv\w*|switch\w* off|turn\w* off|' \
      r'abolish\w*|abrogat\w*|degrad\w*|sequester\w*|falls?|drops?'
TURN = r'loss|lack\w*|absen\w*|deprivation|deprived|deficien\w*|depletion|depleted|removal|removed|withdraw\w*|' \
       r'starv\w*|without|knock\w*|delet\w*|scarc\w*|missing'
SIGNED = re.compile(r'\b(?:(%s)|(%s)|(%s))\b' % (POS, NEG, TURN), re.I)
ABSTAIN = re.compile(r'only answers questions about the mTOR pathway|knowledge (?:graph|base) (?:contains|lists|records|places|holds) '
                     r'no|does not record|holds nothing|not in the knowledge|no information', re.I)


class Matcher:
    """Finds the words of a key fact in a text. '@id' is any name of a knowledge-base entity, 'word*' any word that
    starts so, anything else a whole word or phrase; case does not matter."""

    def __init__(self) -> None:
        self.lex = Lexicon(KB)
        self.ids = {e.id for e in KB.entities}
        self.cache: dict[str, re.Pattern[str]] = {}

    def pattern(self, alt: str) -> re.Pattern[str]:
        if alt not in self.cache:
            body = re.escape(alt[:-1]) + r'\w*' if alt.endswith('*') else re.escape(alt)
            self.cache[alt] = re.compile(r'(?<![\w-])' + body + r'(?![\w-])' if not alt.endswith('*') else r'(?<![\w-])' + body, re.I)
        return self.cache[alt]

    def ents(self, sentence: str) -> set[str]:
        return {v for kind, v, _, _ in self.lex.segment(sentence, True) if kind == 'ent'}

    def group_at(self, group: list[str], sentence: str, ents: set[str]) -> int | None:
        """Where in the sentence the group first occurs (None if it does not)."""
        best = None
        for alt in group:
            if alt.startswith('@'):
                if alt[1:] not in self.ids:
                    raise ValueError('unknown entity ' + alt)
                if alt[1:] in ents:
                    pos = [p for kind, v, p, _ in self.lex.segment(sentence, True) if kind == 'ent' and v == alt[1:]][0]
                    best = pos if best is None else min(best, pos)
            else:
                m = self.pattern(alt).search(sentence)
                if m:
                    best = m.start() if best is None else min(best, m.start())
        return best

    def holds(self, fact: dict, text: str) -> bool:
        """The fact holds if one sentence of the text contains every group and, when the fact has a sign, its first group
        comes before its second (or after it, in the passive: "... by X") and the signed words of that sentence
        multiply to that sign."""
        for s in sentences(text):
            ents = self.ents(s)
            at = [self.group_at(g, s, ents) for g in fact['all']]
            if any(a is None for a in at):
                continue
            if fact.get('sign') is None:
                return True
            p1, p2 = at[0], at[1] if len(at) > 1 else at[0]
            assert p1 is not None and p2 is not None
            if p1 > p2 and not re.search(r'\bby\b', s[p2:p1]):     # the relation read backwards, unless in the passive
                continue
            sign = sentence_sign(s)
            if sign is not None and sign == fact['sign']:
                return True
        return False


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]


def sentence_sign(s: str) -> int | None:
    """The product of the signed words of a sentence: +1 for words of increase, -1 for words of decrease and for words
    that turn a relation round ("loss of", "without"). None if the sentence has no signed word."""
    signs = [1 if m.group(1) else -1 for m in SIGNED.finditer(s)]
    if not signs:
        return None
    out = 1
    for x in signs:
        out *= x
    return out


def abstains(text: str) -> bool:
    return bool(ABSTAIN.search(text))


def yes_no(text: str) -> bool | None:
    m = re.match(r'\s*(yes|no)\b', text, re.I)
    return None if not m else m.group(1).lower() == 'yes'


class Support:
    """What the knowledge base holds: the signed routes of the graph and the sentences of the passages and cards. Used
    to label the kind of each question and to check the claims of an answer (faithfulness)."""

    def __init__(self, m: Matcher) -> None:
        self.m, self.G = m, Graph()
        texts = [c.t for c in KB.chunks] + ['%s. %s' % (e.k, e.d) for e in KB.entities]
        self.sents = [s for t in texts for s in sentences(t)]

    def graph_holds(self, fact: dict, question: str) -> bool:
        ents = [[a[1:] for a in g if a.startswith('@')] for g in fact['all']]
        if not all(ents):
            return False
        if len(ents) == 1:                               # one entity: it must be linked to an entity of the question
            asked = self.m.ents(question)
            return any(e.o in asked or e.s in asked for x in ents[0] for e in self.G.out_e(x) + self.G.in_e(x))
        for x in ents[0]:
            for y in ents[1]:
                for a, b in ((x, y), (y, x)):
                    r = self.G.routes(a, b)
                    edge = any(e.o == b for e in self.G.out_e(a))
                    if fact.get('sign') is None and (edge or r) or r and a == x and r.main.sign == fact['sign']:
                        return True
        return False

    def text_holds(self, fact: dict) -> bool:
        return any(self.m.holds(fact, s) for s in self.sents)

    def kind(self, item: dict) -> str:
        """graph: the graph holds every key fact; text: the graph or the passages hold every one; otherwise outside."""
        if all(self.graph_holds(f, item['q']) for f in item['facts']):
            return 'graph'
        if all(self.graph_holds(f, item['q']) or self.text_holds(f) for f in item['facts']):
            return 'text'
        return 'outside'

    def claims(self, text: str) -> list[tuple[str, str, int]]:
        """Claims of a text: two entities of one sentence and the sign of the signed words of that sentence."""
        out = []
        for s in sentences(text):
            seg = [v for kind, v, _, _ in self.m.lex.segment(s, True) if kind == 'ent']
            sign = sentence_sign(s)
            if len(seg) >= 2 and sign is not None:
                out.append((seg[0], seg[-1], sign))
        return out

    def supported(self, claim: tuple[str, str, int]) -> bool:
        x, y, sign = claim
        r = self.G.routes(x, y)
        if r and (r.main.sign == sign or r.opp and r.opp.sign == sign):
            return True
        return self.text_holds({'all': [['@' + x], ['@' + y]], 'sign': sign})


def load() -> list[dict]:
    """The frozen questions. A file that differs from the frozen one is refused: the test part must stay as it was."""
    with open(os.path.join(HERE, 'questions.json'), 'rb') as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != FROZEN:
        raise SystemExit('bench/questions.json is not the frozen file (SHA-256 differs); restore it with git.')
    return json.loads(raw.decode('utf-8'))['items']


def score(eng: Engine, items: list[dict], m: Matcher, sup: Support) -> list[dict]:
    rows = []
    for it in items:
        r = eng.answer(it['q'])
        text = r.text
        row = {'id': it['id'], 'part': it['part'], 'kind': it['kind'], 'mode': r.mode, 'abstains': abstains(text)}
        if it['kind'] == 'outside':
            row['right'] = row['abstains']
        else:
            found = [m.holds(f, text) for f in it['facts']]
            wrong = [m.holds(f, text) for f in it['wrong']]
            yes_ok = it['yes'] is None or yes_no(text) == it['yes']
            row.update(found=sum(found), of=len(found), yes_ok=yes_ok, right=all(found) and yes_ok and not any(wrong))
        cl = sup.claims(text)
        row.update(claims=len(cl), supported=sum(sup.supported(c) for c in cl), text=text)
        rows.append(row)
    return rows


def report(rows: list[dict], items: dict[str, dict], show: set[str], m: Matcher) -> None:
    for part in ('dev', 'test'):
        rs = [r for r in rows if r['part'] == part]
        print('%s: %d questions' % (part, len(rs)))
        for kind in ('graph', 'text', 'outside'):
            ks = [r for r in rs if r['kind'] == kind]
            if kind == 'outside':
                print('  outside the knowledge base %3d   abstained %d' % (len(ks), sum(r['right'] for r in ks)))
            else:
                print('  %-26s %3d   right %d   all facts %d   a fact missing %d   abstained wrongly %d' % (
                    kind + ' questions', len(ks), sum(r['right'] for r in ks), sum(r['found'] == r['of'] for r in ks),
                    sum(r['found'] < r['of'] for r in ks), sum(r['abstains'] for r in ks)))
        claims, sup = sum(r['claims'] for r in rs), sum(r['supported'] for r in rs)
        print('  claims in the answers %d, supported by the knowledge base %d' % (claims, sup))
    for r in rows:
        if r['part'] in show:
            it = items[r['id']]
            print('\n%s [%s, %s, level %d] %s\n   %s: %s' % (r['id'], r['part'], r['kind'], it['level'], it['q'], r['mode'], r['text']))
            if r['kind'] != 'outside':
                miss = [f['says'] for f in it['facts'] if not m.holds(f, r['text'])]
                print('   %s%s' % ('right' if r['right'] else 'not right', '; missing: ' + '; '.join(miss) if miss else ''))


def main() -> None:
    reader = sys.argv[sys.argv.index('--reader') + 1] if '--reader' in sys.argv[:-1] else 'model'
    eng = Engine.load(reader=reader)
    if eng.model is None:
        raise SystemExit('There is no trained model in out/model.json.')
    if reader != 'model':
        print('reader: %s\n' % reader)
    m = Matcher()
    sup = Support(m)
    items = load()
    rows = score(eng, items, m, sup)
    report(rows, {it['id']: it for it in items}, {'dev', 'test'} if '--reveal' in sys.argv else {'dev'}, m)


if __name__ == '__main__':
    main()
