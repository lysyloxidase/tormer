"""TORmer, step 3: the text layer. Normalisation, the entity lexicon (linker), the tokenizer
(one token per entity and per phosphorylation site, byte-pair encoding for everything else)
and the detokenizer.

Run:  python -m tormer.language.text
"""
import re
from collections.abc import Iterable
from typing import Any

from tormer.knowledge.base import KB as KnowledgeBase
from tormer.knowledge.base import Entity

Segment = tuple[str, str, int, int]                    # (kind, value, position, length)

# Character-for-character folding (the string keeps its length, so positions in folded and original text agree).
FOLD = {'α': 'a', 'β': 'b', 'é': 'e', '–': '-', '—': '-', '‑': '-', '’': "'", '‘': "'"}
MECHS = ['phos', 'bind', 'gap', 'gef', 'txn', 'tln', 'recruit', 'allo', 'atp', 'degr', 'stab', 'anchor', 'prod', 'prec', 'dephos']
INTENTS = ['EFFECT', 'YESNO', 'PERTURB', 'OUT', 'IN', 'PARTS', 'PARTOF', 'SITE', 'SUBSTR', 'KINASES', 'WHERE', 'DIS',
           'DEFINE', 'TEXT', 'OOD']
SPECIALS = ['<pad>', '<eos>', '<unk>', '<lm>', '<kag>', '<rag>', '<parse>', '<lf>', '<q>', '<a>', '<f>', '<cap>',
            '<+>', '<->', '<0>', '<part>', '<loc@>', '<treat>', '<cause>', '<res>', '<direct>', '<indirect>', '<none>',
            '<up>', '<down>', '<yes>', '<no>', '<cond>', '<fb>', '<;>', '<drug>'] + ['m:' + m for m in MECHS] + ['I:' + i for i in INTENTS]
PUNCT = ['.', ',', ';', ':', '?', '!', '(', ')', '/', '-', '–', '%', '"', "'", '+', '=', '>', '<']
SITE_RE = re.compile(r'(Ser|Thr|Tyr)\d+$')
MARK = re.compile(r'(⟦[^⟧]*⟧)')      # ⟦E:mTORC1⟧, ⟦<kag>⟧, ⟦I:EFFECT⟧ ... mark single tokens inside a string


def strip(s: str) -> str:
    return ''.join(FOLD.get(c, c) for c in s)


def norm(s: str) -> str:
    return strip(s).lower()


def is_capitalized(w: str) -> bool:
    return len(w) > 0 and w[0] != w[0].lower() and w[1:] == w[1:].lower()


# ---------- lexicon: every surface form of an entity (label, synonyms, question-only synonyms) -> its id ----------
class Lexicon:
    def __init__(self, KB: type[KnowledgeBase]) -> None:
        self.ents, self.by_id = KB.entities, KB.by_id
        self.map: dict[str, list[dict[str, Any]]] = {}

        def add(surface: str, e: Entity, question_only: bool) -> None:
            forms, low = self.map.setdefault(norm(surface), []), surface.lower()
            if not any(m['id'] == e.id and m['low'] == low for m in forms):
                forms.append({'id': e.id, 'q': question_only, 'cs': surface if e.cs else None, 'low': low})

        for e in self.ents:
            add(e.l, e, False)
        for e in self.ents:
            for a in e.al or []:
                add(a, e, False)
            for a in e.qal or []:
                add(a, e, True)
        self.by_first: dict[str, list[str]] = {}             # first two characters -> forms, longest first
        for k in self.map:
            self.by_first.setdefault(k[:2], []).append(k)
        for forms in self.by_first.values():
            forms.sort(key=len, reverse=True)

    def match_at(self, text: str, nt: str, i: int, query: bool) -> tuple[str, int] | None:
        """Longest entity name that starts at position i and ends on a word boundary: (id, length) or None."""
        for k in self.by_first.get(nt[i:i + 2], ()):
            j = i + len(k)
            if not nt.startswith(k, i) or (j < len(text) and text[j].isalnum()):
                continue
            raw = text[i:j]
            ok = [m for m in self.map[k] if (query or not m['q']) and (not m['cs'] or raw == m['cs'])]
            if ok:
                return next((m for m in ok if m['low'] == raw.lower()), ok[0])['id'], len(k)
        return None

    def segment(self, text: str, query: bool = False) -> list[Segment]:
        """Splits text into segments (kind, value, position, length); kind is ent, site, word or punct."""
        nt, i, n = norm(text), 0, len(text)
        out: list[Segment] = []
        al = lambda j: 0 <= j < n and text[j].isalnum()
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if al(i) and not al(i - 1):
                m = self.match_at(text, nt, i, query)
                if m:
                    out.append(('ent', m[0], i, m[1]))
                    i += m[1]
                    if query and nt[i:i + 2] == "'s" and not al(i + 2):    # "mTORC1's" in a question
                        i += 2
                    continue
            if al(i):
                j = i
                while j < n and (al(j) or (nt[j] == "'" and al(j - 1) and al(j + 1))):
                    j += 1
                w = text[i:j].replace('’', "'").replace('‘', "'")
                out.append(('site' if SITE_RE.match(w) else 'word', w, i, j - i))
                i = j
                continue
            p = {'—': '-', '‑': '-', '’': "'", '‘': "'", '“': '"', '”': '"'}.get(ch, ch)
            if p in '-–':
                p = '-' if al(i - 1) and al(i + 1) else '–'
            out.append(('punct', p, i, 1))
            i += 1
        return out


# ---------- byte-pair encoding, learned from a word-frequency table ----------
def train_bpe(word_freq: Iterable[tuple[str, int]], n_merges: int) -> list[tuple[str, str]]:
    """Returns the list of merges [(a, b), ...]. The first symbol of a word carries the marker "▁"."""
    words = [(['▁' + w[0]] + list(w[1:]), f) for w, f in word_freq]
    merges: list[tuple[str, str]] = []
    for _ in range(n_merges):
        count: dict[str, int] = {}
        for s, f in words:
            for a, b in zip(s, s[1:]):
                count[a + '\x01' + b] = count.get(a + '\x01' + b, 0) + f
        best: str | None = None
        bc = 1
        for k, c in count.items():                  # the most frequent pair; ties go to the smaller key
            if c > bc or (c == bc and best is not None and k < best):
                best, bc = k, c
        if best is None:
            break
        a, b = best.split('\x01')
        merges.append((a, b))
        for s, _f in words:
            i = 0
            while i + 1 < len(s):
                if s[i] == a and s[i + 1] == b:
                    s[i:i + 2] = [a + b]
                i += 1
    return merges


# ---------- tokenizer ----------
class Tokenizer:
    """definition = {'merges': [[a, b], ...], 'sites': [...], 'chars': [...]} is the training result.
    Vocabulary layout: specials | one token per entity | one per phosphorylation site | punctuation | characters | merges."""

    def __init__(self, KB: type[KnowledgeBase], definition: dict[str, Any]) -> None:
        self.lex, self.definition = Lexicon(KB), definition
        self.vocab: list[str] = []
        self.id: dict[str, int] = {}

        def add(t: str) -> None:
            if t not in self.id:
                self.id[t] = len(self.vocab)
                self.vocab.append(t)

        for t in SPECIALS:
            add(t)
        self.n_special = self.ent_lo = len(self.vocab)
        for e in KB.entities:
            add('E:' + e.id)
        self.ent_hi = self.site_lo = len(self.vocab)
        for s in definition['sites']:
            add('S:' + s)
        self.site_hi = len(self.vocab)
        for p in PUNCT:
            add('P:' + p)
        for c in definition['chars']:
            add('▁' + c)
            add(c)
        for a, b in definition['merges']:
            add(a + b)
        self.rank = {a + '\x01' + b: i for i, (a, b) in enumerate(definition['merges'])}
        self.cache: dict[str, list[int]] = {}
        self.S = {s: self.id[s] for s in SPECIALS}

    def bpe(self, w: str) -> list[int]:
        if w in self.cache:
            return self.cache[w]
        s = ['▁' + w[0]] + list(w[1:])
        while True:                                  # merge the adjacent pair that was learned earliest
            best, at = len(self.rank), -1
            for i in range(len(s) - 1):
                r = self.rank.get(s[i] + '\x01' + s[i + 1], best)
                if r < best:
                    best, at = r, i
            if at < 0:
                break
            s[at:at + 2] = [s[at] + s[at + 1]]
        ids = self.cache[w] = [self.id.get(x, self.S['<unk>']) for x in s]
        return ids

    def encode_segs(self, segs: Iterable[Segment], text: str, out: list[int]) -> list[int]:
        S = self.S
        for kind, v, pos, _ in segs:
            if kind == 'ent':
                if self.lex.by_id[v].c and text[pos] != text[pos].lower():
                    out.append(S['<cap>'])
                out.append(self.id['E:' + v])
            elif kind == 'site':
                out.extend([self.id['S:' + v]] if 'S:' + v in self.id else self.bpe(v))
            elif kind == 'word':
                if is_capitalized(v):
                    out.append(S['<cap>'])
                    v = v.lower()
                out.extend(self.bpe(v))
            else:
                out.append(self.id.get('P:' + v, S['<unk>']))
        return out

    def encode(self, text: str, query: bool = False) -> list[int]:
        """query=True also accepts question-only synonyms ("lysosomal", "RagA", "TOR")."""
        return self.encode_segs(self.lex.segment(text, query), text, [])

    def encode_marked(self, s: str, query: bool = False) -> list[int]:
        """Text with markers: ⟦E:id⟧, ⟦<kag>⟧, ⟦I:EFFECT⟧, ⟦m:phos⟧ become single tokens, the rest is ordinary text."""
        out: list[int] = []
        for part in MARK.split(s):
            if part[:1] == '⟦':
                out.append(self.id[part[1:-1]])
            elif part:
                self.encode_segs(self.lex.segment(part, query), part, out)
        return out

    def is_ent(self, i: int) -> bool:
        return self.ent_lo <= i < self.ent_hi

    def is_site(self, i: int) -> bool:
        return self.site_lo <= i < self.site_hi

    def ent_id(self, i: int) -> str:
        return self.vocab[i][2:]

    def decode(self, ids: Iterable[int], special: bool = False) -> str:
        """Tokens -> text: entity labels, capital letters, spacing around punctuation."""
        out, cap, glue = '', False, True

        def put(s: str) -> None:                     # a piece that starts a word
            nonlocal out, cap, glue
            if cap:
                s, cap = s[0].upper() + s[1:], False
            out += (' ' if out and not glue else '') + s
            glue = False

        for i in ids:
            t = self.vocab[i] if 0 <= i < len(self.vocab) else None
            if t is None:
                continue
            if i == self.S['<cap>']:
                cap = True
            elif i < self.n_special:
                if special:
                    put(t)
                cap = False
            elif self.is_ent(i):
                e = self.lex.by_id[t[2:]]
                cap = cap and bool(e.c)
                put(e.l)
            elif self.is_site(i):
                cap = False
                put(t[2:])
            elif t.startswith('P:'):
                p = t[2:]
                if p in '("':
                    out += (' ' if out and not glue else '') + p
                    glue = True
                elif p in '/-':
                    out += p
                    glue = True
                else:
                    out += ' –' if p == '–' else p
                    glue = False
            elif t[0] == '▁':
                put(t[1:])
            else:
                out += t
                glue = False
        return out


if __name__ == '__main__':
    from tormer.knowledge.base import KB
    lex = Lexicon(KB)
    q = "Does Rapamycin block mTORC1's phosphorylation of p70S6K at Thr389?"
    print('question:', q)
    print('segments:', ' | '.join('%s:%s' % (k, v) for k, v, _, _ in lex.segment(q, True)))
    # a small tokenizer trained on the passages only (the real one is trained in datagen.py, on all training text)
    freq: dict[str, int] = {}
    sites: set[str] = set()
    for c in KB.chunks:
        for kind, v, _, _ in lex.segment(c.t):
            if kind == 'site':
                sites.add(v)
            elif kind == 'word':
                w = v.lower() if is_capitalized(v) else v
                freq[w] = freq.get(w, 0) + 1
    merges = train_bpe(list(freq.items()), 300)
    tok = Tokenizer(KB, {'merges': merges, 'sites': sorted(sites), 'chars': sorted(set(''.join(freq)))})
    print('first merges:', ' '.join(a + '+' + b for a, b in merges[:12]))
    print('vocabulary: %d tokens = %d special + %d entities + %d sites + %d punctuation, characters and merges'
          % (len(tok.vocab), tok.n_special, tok.ent_hi - tok.ent_lo, tok.site_hi - tok.site_lo, len(tok.vocab) - tok.site_hi))
    ids = tok.encode(q, True)
    print('tokens:  ', ' '.join(tok.vocab[i] for i in ids))
    print('decoded: ', tok.decode(ids))
    same = sum(tok.decode(tok.encode(c.t)) == c.t for c in KB.chunks)
    print('round trip: %d of %d passages come back unchanged' % (same, len(KB.chunks)))
