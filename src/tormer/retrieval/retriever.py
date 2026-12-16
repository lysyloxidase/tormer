"""TORmer, step 16: a search that learns which words lead to which passage.

The search so far matches words and their letters (BM25, character n-grams) and borrows the token embeddings of the
transformer, which were learnt for predicting the next token, not for finding passages. This module trains its own
copy of those embeddings for one job: a question and the record that answers it should point the same way.

The data are the generator's questions about the records (the <rag> part of out/train.bin): each question was written
about one sentence of one record, a passage or an entity card. A question and a record are each the sum of the
embeddings of their tokens, made unit length; the score is the cosine. Training makes the right record win against
all the others (a softmax over every record, with a temperature). The embeddings start from the transformer's
(out/model.json), scaled by how rare each token is among the records, so train the transformer first.

The result is a third ranking, fused with the vectors and BM25 as before (vectordb.py, reciprocal rank fusion).
What it helps with and what it does not: docs/adr/006-search.md.

Train:  python -m tormer retriever                 (writes out/retriever.json; about 3 minutes)
        python -m tormer retriever --steps 300     (a short run to see that everything works)
Options: --seed N, --init random (start from random embeddings instead of the transformer's)
"""
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from math import exp, log, sqrt, sumprod
from typing import Any

from tormer.knowledge.base import KB, Rng, read_bin
from tormer.language.text import Tokenizer
from tormer.paths import OUT
from tormer.retrieval.vectordb import Record, records

PATH = os.path.join(OUT, 'retriever.json')


def vocab_hash(tok: Tokenizer) -> str:
    """A fingerprint of the tokenizer: the embeddings belong to one vocabulary."""
    return hashlib.sha256('\n'.join(tok.vocab).encode('utf-8')).hexdigest()[:16]


class Retriever:
    """A text is the sum of its token embeddings, unit length; a record scores the cosine with the question."""

    def __init__(self, tok: Tokenizer, E: list[list[float]], recs: list[Record]) -> None:
        self.tok, self.E, self.d, self.recs = tok, E, len(E[0]), recs
        self.keep = [i >= tok.n_special and not tok.vocab[i].startswith('P:') for i in range(len(tok.vocab))]
        self.bags = [self.bag(r.itext or r.text) for r in recs]
        self.refresh()

    def bag(self, text: str, query: bool = False) -> list[tuple[int, int]]:
        """The tokens of a text that count (no special tokens, no punctuation), as (token, how often)."""
        b: dict[int, int] = {}
        for i in self.tok.encode(text, query):
            if self.keep[i]:
                b[i] = b.get(i, 0) + 1
        return list(b.items())

    def vec(self, bag: Iterable[tuple[int, int]]) -> tuple[list[float], float]:
        """Sum of the embeddings, and its length."""
        E, v = self.E, [0.0] * self.d
        for t, c in bag:
            v = [a + c * x for a, x in zip(v, E[t])]
        return v, sqrt(sumprod(v, v)) or 1e-9

    def refresh(self) -> None:
        self.R: list[list[float]] = []
        for b in self.bags:
            v, n = self.vec(b)
            self.R.append([x / n for x in v])

    def search(self, q: str, k: int = 5) -> list[tuple[int, float]]:
        """(record index, cosine) of the k best records."""
        v, n = self.vec(self.bag(q, True))
        sc = [sumprod(v, r) / n for r in self.R]
        return sorted(enumerate(sc), key=lambda t: -t[1])[:k]

    def save(self, path: str = PATH, info: dict[str, Any] | None = None) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'vocab': vocab_hash(self.tok), 'records': [r.id for r in self.recs], 'info': info or {},
                       'E': [[round(x, 5) for x in row] for row in self.E]}, f, separators=(',', ':'))

    @classmethod
    def load(cls, tok: Tokenizer, recs: list[Record], path: str = PATH) -> 'Retriever | None':
        """None when there is no file or it belongs to another tokenizer or another set of records."""
        if not os.path.exists(path):
            return None
        with open(path, encoding='utf-8') as f:
            o = json.load(f)
        if o['vocab'] != vocab_hash(tok) or o['records'] != [r.id for r in recs]:
            print('note: %s belongs to another tokenizer or knowledge base; train it again (python -m tormer retriever)' % path)
            return None
        return cls(tok, o['E'], recs)


# ---------- the training data ----------
def questions(tok: Tokenizer, recs: list[Record]) -> list[tuple[str, int]]:
    """The generator's questions about records, from out/train.bin: (question, record index)."""
    S, by_text = tok.S, {r.text: i for i, r in enumerate(recs)}
    seqs, _, _ = read_bin(os.path.join(OUT, 'train.bin'))
    out: list[tuple[str, int]] = []
    for t, _ in seqs:
        if t[0] == S['<rag>']:
            iq, ia = t.index(S['<q>']), t.index(S['<a>'])
            p = tok.decode(t[1:iq])
            if p in by_text:
                out.append((tok.decode(t[iq + 1:ia]), by_text[p]))
    return out


def held_out(tok: Tokenizer, recs: list[Record]) -> list[tuple[str, int]]:
    """The questions the generator held out (out/test.json), for a first look after training."""
    from tormer.language.realizer import Realizer
    plain, idx = Realizer(KB).plain, {r.id: i for i, r in enumerate(recs)}
    with open(os.path.join(OUT, 'test.json'), encoding='utf-8') as f:
        return [(plain(t['q']), idx[t['pid']]) for t in json.load(f)['rag'] if t['pid'] in idx]


# ---------- training ----------
def initial(tok: Tokenizer, recs: list[Record], d: int, rng: Rng, init: str) -> list[list[float]]:
    """Start: a random direction (or the transformer's embedding) for every token, scaled by how rare the token is
    among the records, so that "the" starts small and "raptor" large. Tokens that no record uses start small."""
    keep = [i >= tok.n_special and not tok.vocab[i].startswith('P:') for i in range(len(tok.vocab))]
    df: dict[int, int] = {}
    for r in recs:
        for i in set(tok.encode(r.itext or r.text)):
            df[i] = df.get(i, 0) + 1
    N = len(recs)
    if init == 'model':
        with open(os.path.join(OUT, 'model.json'), encoding='utf-8') as f:
            W = json.load(f)['params']['wte']
        d = len(W[0])
    E: list[list[float]] = []
    for i in range(len(tok.vocab)):
        if init == 'model':
            row = list(W[i])
        else:
            row = [rng.rnd() - 0.5 for _ in range(d)]
        n = sqrt(sumprod(row, row)) or 1.0
        w = log(1 + (N - df[i] + 0.5) / (df[i] + 0.5)) if i in df else 0.5
        E.append([x * w / n if keep[i] else 0.0 for x in row])
    return E


def train(steps: int = 2000, batch: int = 32, lr: float = 0.003, tau: float = 0.05, d: int = 64, seed: int = 1, init: str = 'model',
          log_every: int = 100, report: Callable[[int, Retriever], Any] | None = None) -> tuple[Retriever, dict[str, Any]]:
    with open(os.path.join(OUT, 'tokenizer.json'), encoding='utf-8') as f:
        tok = Tokenizer(KB, json.load(f))
    recs, rng = records(KB), Rng(seed)
    qs = questions(tok, recs)
    print('%d questions about %d records from out/train.bin; embeddings start from %s' % (
        len(qs), len(recs), "the transformer's" if init == 'model' else 'random vectors'), flush=True)
    E = initial(tok, recs, d, rng, init)
    ret = Retriever(tok, E, recs)
    data = [(ret.bag(q, True), y) for q, y in qs]
    data = [(b, y) for b, y in data if b]
    m1 = [[0.0] * ret.d for _ in E]                      # Adam's running means of the gradient and of its square
    m2 = [[0.0] * ret.d for _ in E]
    b1, b2, eps = 0.9, 0.999, 1e-8
    order, pos, t0, run = list(range(len(data))), len(data), time.time(), 0.0
    for step in range(1, steps + 1):
        if pos + batch > len(order):
            rng.shuffle(order)
            pos = 0
        B, pos = [data[i] for i in order[pos:pos + batch]], pos + batch
        # forward: every record, then the questions of the batch against all of them
        R: list[list[float]] = []
        Rn: list[float] = []
        for b in ret.bags:
            v, n = ret.vec(b)
            R.append([x / n for x in v])
            Rn.append(n)
        G: dict[int, list[float]] = {}
        gR: dict[int, list[float]] = {}
        loss = 0.0                                        # gradients of the embeddings and of the unit record vectors
        for qb, y in B:
            u, un = ret.vec(qb)
            u = [x / un for x in u]
            s = [sumprod(u, r) / tau for r in R]
            mx = max(s)
            ex = [exp(z - mx) for z in s]
            Z = sum(ex)
            loss += log(Z) - (s[y] - mx)
            gu = [0.0] * ret.d
            for j, e in enumerate(ex):
                g = e / Z - (j == y)
                if g > 1e-4 or g < -1e-4:              # records with a negligible share are skipped
                    c = g / tau / len(B)
                    gu = [a + c * x for a, x in zip(gu, R[j])]
                    old = gR.get(j)
                    gR[j] = [c * x for x in u] if old is None else [a + c * x for a, x in zip(old, u)]
            dot = sumprod(gu, u)
            du = [(a - dot * x) / un for a, x in zip(gu, u)]      # through the unit length
            for t, c in qb:
                old = G.get(t)
                G[t] = [c * x for x in du] if old is None else [a + c * x for a, x in zip(old, du)]
        for j, gr in gR.items():
            r = R[j]
            dot = sumprod(gr, r)
            dr = [(a - dot * x) / Rn[j] for a, x in zip(gr, r)]
            for t, c in ret.bags[j]:
                old = G.get(t)
                G[t] = [c * x for x in dr] if old is None else [a + c * x for a, x in zip(old, dr)]
        # Adam, on the rows that got a gradient
        a = lr * sqrt(1 - b2 ** step) / (1 - b1 ** step)
        for t, gt in G.items():
            p1, p2, row = m1[t], m2[t], E[t]
            p1[:] = [b1 * x + (1 - b1) * y for x, y in zip(p1, gt)]
            p2[:] = [b2 * x + (1 - b2) * y * y for x, y in zip(p2, gt)]
            row[:] = [w - a * x / (sqrt(v) + eps) for w, x, v in zip(row, p1, p2)]
        run = loss / len(B) if step == 1 else 0.98 * run + 0.02 * loss / len(B)
        if step % log_every == 0 or step == steps:
            print('step %5d/%d  loss %.4f  %.0fs' % (step, steps, run, time.time() - t0), flush=True)
            if report:
                ret.refresh()
                report(step, ret)
    ret.refresh()
    return ret, dict(steps=steps, batch=batch, lr=lr, tau=tau, d=ret.d, seed=seed, init=init,
                     questions=len(data), seconds=round(time.time() - t0))


def first_hits(ret: Retriever, qs: Iterable[tuple[str, int]]) -> int:
    return sum(ret.search(q, 1)[0][0] == y for q, y in qs)


def neighbours(ret: Retriever, words: Sequence[str] = ('block', 'stimulate', 'kinase'), n: int = 5) -> None:
    """The closest words to a few words, in the trained embeddings and in the transformer's: did the training bring
    words of the same meaning together?"""
    with open(os.path.join(OUT, 'model.json'), encoding='utf-8') as f:
        W = json.load(f)['params']['wte']
    tok = ret.tok
    cand = [i for i in range(len(tok.vocab)) if tok.vocab[i].startswith('\u2581') and len(tok.vocab[i]) > 3 and ret.keep[i]]
    unit = lambda v: [x / (sqrt(sumprod(v, v)) or 1) for x in v]
    for name, E in (('trained', ret.E), ("transformer's", W)):
        U = {i: unit(E[i]) for i in cand}
        for w in words:
            i = tok.vocab.index('\u2581' + w) if '\u2581' + w in tok.vocab else None
            if i is not None and i in U:
                best = sorted(((sumprod(U[i], U[j]), tok.vocab[j][1:]) for j in cand if j != i), reverse=True)[:n]
                print('  %-14s %-10s %s' % (name, w, ', '.join('%s %.2f' % (t, c) for c, t in best)))


def main() -> None:
    arg = lambda name, default: type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    init = arg('--init', 'model')
    if init == 'model' and not os.path.exists(os.path.join(OUT, 'model.json')):
        print('out/model.json is missing: train the transformer first (python -m tormer train), or use --init random')
        return
    ret, info = train(steps=arg('--steps', 2000), seed=arg('--seed', 1), init=init)
    ret.save(info=info)
    held = held_out(ret.tok, ret.recs)
    print('right record first, this search alone: %d of %d held-out questions' % (first_hits(ret, held), len(held)))
    print('written to %s' % PATH)
    if init == 'model':
        print('closest words (cosine), in the trained embeddings and in the transformer\'s:')
        neighbours(ret)


if __name__ == '__main__':
    main()
