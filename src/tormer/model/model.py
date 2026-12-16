"""TORmer, step 8: the transformer, written from scratch (decoder-only, layer norm before each block,
input and output embeddings shared). This file holds the parameters and the forward pass for one token
at a time, which is what the model uses when it answers. Training (the same forward pass for whole
batches, the backward pass and the optimizer) is in train.py.

A parameter set P is a dict of matrices; a matrix is a list of rows; a row is a list of floats:
    wte      V x D    token embeddings (also used, transposed, to turn the last vector into token scores)
    wpe      C x D    position embeddings
    l0.ln1   2 x D    layer norm before attention: row 0 gain, row 1 bias
    l0.qkv   3D x D   rows 0..D-1 make the query, D..2D-1 the key, 2D..3D-1 the value
    l0.wo    D x D    output projection of attention
    l0.ln2   2 x D    layer norm before the feed-forward block
    l0.w1    F x D    feed-forward, first matrix      l0.w2   D x F   second matrix
    lnf      2 x D    final layer norm
(V vocabulary, C context length, D width, L layers, H heads, F width of the feed-forward block.)

Run:  python -m tormer.model.model
"""
import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from math import exp, log, sqrt, sumprod, tanh
from operator import add
from typing import Any

from tormer.knowledge.base import Rng

EPS = 1e-5
GELU_C = 0.7978845608028654            # sqrt(2 / pi)
Vec = list[float]
Mat = list[list[float]]
Params = dict[str, Mat]                 # name -> matrix, see the table above
State = dict[str, Any]                  # the memory of a running text, see Model.new_state


def init_params(cfg: dict[str, int], seed: int = 1) -> Params:
    """Random starting weights: small normal numbers; the matrices that write into the residual stream start smaller."""
    rng, D, F, L = Rng(seed), cfg['D'], cfg['F'], cfg['L']
    mat = lambda rows, cols, std: [[std * rng.normal() for _ in range(cols)] for _ in range(rows)]
    norm = lambda: [[1.0] * D, [0.0] * D]
    P: Params = {'wte': mat(cfg['V'], D, 0.02), 'wpe': mat(cfg['C'], D, 0.01)}
    for l in range(L):
        P['l%d.ln1' % l] = norm()
        P['l%d.qkv' % l] = mat(3 * D, D, 0.02)
        P['l%d.wo' % l] = mat(D, D, 0.02 / sqrt(2 * L))
        P['l%d.ln2' % l] = norm()
        P['l%d.w1' % l] = mat(F, D, 0.02)
        P['l%d.w2' % l] = mat(D, F, 0.02 / sqrt(2 * L))
    P['lnf'] = norm()
    return P


def n_params(P: Params) -> int:
    return sum(len(row) for m in P.values() for row in m)


def replace(tmp: str, path: str) -> None:
    """Puts a finished file in place of the old one. On Windows another program (a virus scanner, or engine.py reading
    the model) may hold the old file for a moment; then the attempt is repeated."""
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def save(path: str, cfg: dict[str, int], P: Params, **extra: Any) -> None:
    """Writes the model as JSON: first to a temporary file, then in place of the old one, so that an interruption
    never leaves a half-written model behind."""
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dict(extra, config=cfg, params=P), f)
    replace(path + '.tmp', path)


def load(path: str) -> tuple[dict[str, int], Params, dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    return d['config'], d['params'], d


def layer_norm(x: Sequence[float], gb: Sequence[Sequence[float]]) -> Vec:
    """Shift and scale a vector to mean 0 and variance 1, then apply the learned gain and bias."""
    m = sum(x) / len(x)
    c = [v - m for v in x]
    r = 1.0 / sqrt(sumprod(c, c) / len(x) + EPS)
    return [ci * r * g + b for ci, g, b in zip(c, gb[0], gb[1])]


def gelu(h: Iterable[float]) -> Vec:
    """The activation function of the feed-forward block (a smooth version of max(0, x))."""
    return [0.5 * x * (1.0 + tanh(GELU_C * (x + 0.044715 * x * x * x))) for x in h]


def softmax(scores: Sequence[float]) -> Vec:
    mx = max(scores)
    e = [exp(s - mx) for s in scores]
    z = 1.0 / sum(e)
    return [v * z for v in e]


class Model:
    def __init__(self, cfg: dict[str, int], P: Params) -> None:
        self.cfg, self.P = cfg, P
        self.V, self.C, self.D, self.L, self.H = cfg['V'], cfg['C'], cfg['D'], cfg['L'], cfg['H']
        self.dh = self.D // self.H
        self.scale = 1.0 / sqrt(self.dh)

    def new_state(self) -> State:
        """The memory of a running text: per layer and head, the keys and the values of all tokens read so far."""
        return {'n': 0, 'k': [[[] for _ in range(self.H)] for _ in range(self.L)],
                'v': [[[[] for _ in range(self.dh)] for _ in range(self.H)] for _ in range(self.L)]}

    def step(self, tok: int, st: State, want_scores: bool = True) -> Vec | None:
        """Reads one token. Returns the scores (logits) of every possible next token, or None when not wanted."""
        P, D, dh = self.P, self.D, self.dh
        x = list(map(add, P['wte'][tok], P['wpe'][st['n']]))
        for l in range(self.L):
            # attention: every token looks back at the tokens before it
            qkv = [sumprod(a, w) for a in [layer_norm(x, P['l%d.ln1' % l])] for w in P['l%d.qkv' % l]]
            y: Vec = []
            for h in range(self.H):
                lo = h * dh
                q, keys, vcols = qkv[lo:lo + dh], st['k'][l][h], st['v'][l][h]
                keys.append(qkv[D + lo:D + lo + dh])
                for col, v in zip(vcols, qkv[2 * D + lo:2 * D + lo + dh]):
                    col.append(v)
                p = softmax([sumprod(q, k) * self.scale for k in keys])        # how much to take from each earlier token
                y += [sumprod(p, col) for col in vcols]
            x = list(map(add, x, [sumprod(y, w) for w in P['l%d.wo' % l]]))
            # feed-forward block: each token on its own
            a = layer_norm(x, P['l%d.ln2' % l])
            hidden = gelu([sumprod(a, w) for w in P['l%d.w1' % l]])
            x = list(map(add, x, [sumprod(hidden, w) for w in P['l%d.w2' % l]]))
        st['n'] += 1
        if not want_scores:
            return None
        xf = layer_norm(x, P['lnf'])
        return [sumprod(xf, e) for e in P['wte']]

    def read(self, ids: Sequence[int], st: State | None = None) -> tuple[State, Vec | None]:
        """Reads a prompt; returns (state, scores after the last token)."""
        st = st or self.new_state()
        scores: Vec | None = None
        for i, t in enumerate(ids):
            scores = self.step(t, st, i == len(ids) - 1)
        return st, scores

    def generate(self, ids: Sequence[int], eos: int, max_new: int = 64, mask: Callable[[Vec, list[int]], Any] | None = None,
                 temperature: float = 0, rng: Rng | None = None) -> list[int]:
        """Continues a prompt token by token until <eos>. mask(scores, out) may forbid tokens by setting their score to
        -inf. temperature 0 takes the most likely token; above 0 the next token is drawn at random."""
        st, scores = self.read(ids)
        out: list[int] = []
        while len(out) < max_new:
            assert scores is not None                    # read() and step() give the scores of the last token
            if mask:
                mask(scores, out)
            if temperature > 0:
                assert rng is not None
                p, r, nxt = softmax([s / temperature for s in scores]), rng.rnd(), 0
                while nxt < len(p) - 1 and r >= p[nxt]:
                    r -= p[nxt]
                    nxt += 1
            else:
                nxt = max(range(len(scores)), key=scores.__getitem__)
            if nxt == eos or st['n'] >= self.C:
                break
            out.append(nxt)
            scores = self.step(nxt, st)
        return out

    def loss(self, toks: Sequence[int], astart: int) -> float:
        """Average surprise (cross-entropy) of the model over the answer part of one training sequence."""
        st, total, n = self.new_state(), 0.0, 0
        for t in range(len(toks) - 1):
            scores = self.step(toks[t], st, t + 1 >= astart)
            if scores:
                mx = max(scores)
                total += log(sum(exp(s - mx) for s in scores)) - (scores[toks[t + 1]] - mx)
                n += 1
        return total / n


if __name__ == '__main__':
    from tormer.knowledge.base import read_bin
    from tormer.paths import OUT as out
    seqs, V, C = read_bin(os.path.join(out, 'val.bin'))
    cfg = {'V': V, 'C': C, 'D': 64, 'L': 3, 'H': 4, 'F': 128}
    P = init_params(cfg, seed=1)
    m = Model(cfg, P)
    print('model: %d parameters (vocabulary %d, context %d, width %d, layers %d, heads %d)' % (n_params(P), V, C, cfg['D'], cfg['L'], cfg['H']))
    for name, mat in P.items():
        if not name.startswith('l') or name.startswith('l0.') or name == 'lnf':
            print('   %-7s %4d x %-4d' % (name, len(mat), len(mat[0])))
    t0, n = time.time(), 0
    losses: list[float] = []
    for toks, astart in seqs[:20]:
        losses.append(m.loss(toks, astart))
        n += len(toks) - 1
    dt = time.time() - t0
    print('untrained model, 20 validation sequences: loss %.3f   (a blind guess among %d tokens costs ln %d = %.3f)'
          % (sum(losses) / len(losses), V, V, log(V)))
    print('speed: %.0f tokens per second on one core' % (n / dt))
