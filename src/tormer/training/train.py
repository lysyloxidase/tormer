"""TORmer, step 9: training the transformer. Everything is written by hand: the forward pass for a whole
group of sequences, the backward pass (backpropagation), the AdamW optimizer, the learning-rate schedule.
The only speed-ups are math.sumprod (a dot product from Python's standard library) and several processes.

Run:  python -m tormer train --check              gradient check on a tiny model (do this first)
      python -m tormer train                      the full training run (writes out/model.json every 200 steps)
      python -m tormer train --resume             continue an interrupted run from the last saved step
      python -m tormer train --steps 60 --name trial     a short trial run
"""
import argparse
import gc
import os
import pickle
import signal
import time
from math import cos, exp, log, pi, sqrt, sumprod, tanh
from multiprocessing import Pool
from multiprocessing.pool import Pool as ProcessPool
from operator import add, mul
from typing import Any

from tormer.knowledge.base import Rng, read_bin
from tormer.model.model import EPS, GELU_C, Mat, Model, Params, init_params, n_params, replace, save
from tormer.paths import OUT

SHARDS = 12                            # a batch is always cut into 12 groups, whatever the number of processes
DECAY = ('qkv', 'wo', 'w1', 'w2', 'w3')   # weight decay only on these matrices (w3: SwiGLU, train_torch only)
B1, B2, WD = 0.9, 0.98, 0.01


# ---------- building blocks: each has a forward function and the matching backward function ----------
Seq = tuple[list[int], int]                              # (tokens, where the answer starts)
Pass = tuple[float, int, int, Params | None]             # (loss sum, tokens, sequences, gradients)


def lin(X: Mat, W: Mat) -> Mat:
    """Y = X W^T: every row of X (one token) times every row of W."""
    return [[sumprod(x, w) for w in W] for x in X]


def lin_back(dY: Mat, W: Mat) -> Mat:
    """Gradient with respect to the input of lin: dX = dY W."""
    cols = list(zip(*W))
    return [[sumprod(d, c) for c in cols] for d in dY]


def grad_w(dY: Mat, X: Mat) -> Mat:
    """Gradient with respect to the matrix of lin: dW = dY^T X, summed over all tokens."""
    cols = list(zip(*X))
    return [[sumprod(d, c) for c in cols] for d in zip(*dY)]


def add_rows(A: Mat, B: Mat) -> Mat:
    return [list(map(add, a, b)) for a, b in zip(A, B)]


def ln_fwd(X: Mat, gb: Mat) -> tuple[Mat, list[tuple[list[float], float]]]:
    g, b, n, Y, cache = gb[0], gb[1], len(gb[0]), [], []
    for x in X:
        m = sum(x) / n
        c = [v - m for v in x]
        r = 1.0 / sqrt(sumprod(c, c) / n + EPS)
        xh = [v * r for v in c]
        Y.append([h * gi + bi for h, gi, bi in zip(xh, g, b)])
        cache.append((xh, r))
    return Y, cache


def ln_back(dY: Mat, cache: list[tuple[list[float], float]], gb: Mat) -> tuple[Mat, Mat]:
    g, n, dX = gb[0], len(gb[0]), []
    for d, (xh, r) in zip(dY, cache):
        dh = list(map(mul, d, g))
        m1, m2 = sum(dh) / n, sumprod(dh, xh) / n
        dX.append([r * (a - m1 - h * m2) for a, h in zip(dh, xh)])
    dcols = list(zip(*dY))
    return dX, [[sumprod(d, h) for d, h in zip(dcols, zip(*[c[0] for c in cache]))], [sum(d) for d in dcols]]


def gelu_fwd(Hm: Mat) -> tuple[Mat, Mat]:
    A, dA = [], []
    for h in Hm:
        th = [tanh(GELU_C * (x + 0.044715 * x * x * x)) for x in h]
        A.append([0.5 * x * (1.0 + t) for x, t in zip(h, th)])
        dA.append([0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 0.134145 * x * x) for x, t in zip(h, th)])
    return A, dA


def att_fwd(QKV: Mat, spans: list[tuple[int, int]], D: int, H: int) -> tuple[Mat, list[Mat]]:
    """Causal self-attention. QKV: one row per token = query | key | value. spans: (first row, length) of every sequence.
    Returns the output rows and, for the backward pass, the attention weights of every (sequence, head)."""
    dh = D // H
    scale = 1.0 / sqrt(dh)
    Y: Mat = [[] for _ in QKV]
    weights: list[Mat] = []
    for o, T in spans:
        rows = QKV[o:o + T]
        for h in range(H):
            lo = h * dh
            q = [r[lo:lo + dh] for r in rows]
            k = [r[D + lo:D + lo + dh] for r in rows]
            vcols = list(zip(*[r[2 * D + lo:2 * D + lo + dh] for r in rows]))
            Ps = []
            for t in range(T):
                qt = q[t]
                s = [sumprod(qt, kk) for kk in k[:t + 1]]              # scores against all tokens up to this one
                mx = max(s)
                e = [exp((a - mx) * scale) for a in s]
                z = 1.0 / sum(e)
                p = [a * z for a in e]                                 # softmax: the attention weights
                Ps.append(p)
                Y[o + t] += [sumprod(p, c[:t + 1]) for c in vcols]     # weighted mix of the values
            weights.append(Ps)
    return Y, weights


def att_back(dY: Mat, QKV: Mat, weights: list[Mat], spans: list[tuple[int, int]], D: int, H: int) -> Mat:
    dh = D // H
    scale, it = 1.0 / sqrt(dh), iter(weights)
    dQKV: list[Any] = [None] * len(QKV)                  # every row is filled below
    for o, T in spans:
        rows, zeros = QKV[o:o + T], [0.0] * T
        dq: Mat = [[] for _ in range(T)]
        dk: Mat = [[] for _ in range(T)]
        dv: Mat = [[] for _ in range(T)]
        for h in range(H):
            lo, Ps = h * dh, next(it)
            q = [r[lo:lo + dh] for r in rows]
            k = [r[D + lo:D + lo + dh] for r in rows]
            v = [r[2 * D + lo:2 * D + lo + dh] for r in rows]
            dy = [r[lo:lo + dh] for r in dY[o:o + T]]
            dycols, kcols, qcols = list(zip(*dy)), list(zip(*k)), list(zip(*q))
            for s, pc in enumerate(zip(*[p + zeros[t + 1:] for t, p in enumerate(Ps)])):
                dv[s] += [sumprod(pc, c) for c in dycols]              # value s was used by every later token
            DS = []
            for t in range(T):
                p, d = Ps[t], dy[t]
                dp = [sumprod(d, vv) for vv in v[:t + 1]]
                dot = sumprod(p, dp)
                ds = [a * (b - dot) * scale for a, b in zip(p, dp)]    # back through the softmax
                DS.append(ds)
                dq[t] += [sumprod(ds, c[:t + 1]) for c in kcols]
            for s, dc in enumerate(zip(*[ds + zeros[t + 1:] for t, ds in enumerate(DS)])):
                dk[s] += [sumprod(dc, c) for c in qcols]
        for t in range(T):
            dQKV[o + t] = dq[t] + dk[t] + dv[t]
    return dQKV


# ---------- one pass over a group of sequences ----------
def group_pass(P: Params, cfg: dict[str, int], seqs: list[Seq], backward: bool = True) -> Pass:
    """Forward pass and (if wanted) backward pass over a group of sequences (tokens, start of the answer).
    Returns (sum of the losses, number of predicted tokens, number of correct ones, gradients)."""
    D, L, H, wte, wpe = cfg['D'], cfg['L'], cfg['H'], P['wte'], P['wpe']
    toks: list[int] = []
    pos: list[int] = []
    spans: list[tuple[int, int]] = []
    targets: list[tuple[int, int]] = []              # (row, the token it should predict)
    for s, astart in seqs:                               # token t predicts token t + 1; only the answer part counts
        o, T = len(toks), len(s) - 1
        toks += s[:-1]
        pos += range(T)
        spans.append((o, T))
        targets += [(o + t, s[t + 1]) for t in range(max(astart - 1, 0), T)]
    X, cache = [list(map(add, wte[t], wpe[p])) for t, p in zip(toks, pos)], []
    for l in range(L):
        n = 'l%d.' % l
        A1, c1 = ln_fwd(X, P[n + 'ln1'])
        QKV = lin(A1, P[n + 'qkv'])
        Y, weights = att_fwd(QKV, spans, D, H)
        X = add_rows(X, lin(Y, P[n + 'wo']))
        A2, c2 = ln_fwd(X, P[n + 'ln2'])
        GA, dGA = gelu_fwd(lin(A2, P[n + 'w1']))
        X = add_rows(X, lin(GA, P[n + 'w2']))
        cache.append((A1, c1, QKV, Y, weights, A2, c2, GA, dGA))
    XF, cf = ln_fwd(X, P['lnf'])
    loss, correct, dS = 0.0, 0, []
    for i, target in targets:
        s = [sumprod(XF[i], e) for e in wte]             # the score of every token of the vocabulary
        mx = max(s)
        e = [exp(a - mx) for a in s]
        z = sum(e)
        loss += log(z) - (s[target] - mx)                # cross-entropy: minus the log-probability of the right token
        correct += s[target] == mx
        if backward:
            p = [a / z for a in e]
            p[target] -= 1.0                             # gradient of the loss with respect to the scores
            dS.append(p)
    if not backward:
        return loss, len(targets), correct, None
    G, wcols = {}, list(zip(*wte))
    G['wte'] = grad_w(dS, [XF[i] for i, _ in targets])
    dXF = [[0.0] * D for _ in X]
    for (i, _), d in zip(targets, dS):
        dXF[i] = [sumprod(d, c) for c in wcols]
    dX, G['lnf'] = ln_back(dXF, cf, P['lnf'])
    for l in reversed(range(L)):
        n = 'l%d.' % l
        A1, c1, QKV, Y, weights, A2, c2, GA, dGA = cache[l]
        G[n + 'w2'] = grad_w(dX, GA)                     # feed-forward block
        dH = [list(map(mul, a, b)) for a, b in zip(lin_back(dX, P[n + 'w2']), dGA)]
        G[n + 'w1'] = grad_w(dH, A2)
        d2, G[n + 'ln2'] = ln_back(lin_back(dH, P[n + 'w1']), c2, P[n + 'ln2'])
        dX = add_rows(dX, d2)
        G[n + 'wo'] = grad_w(dX, Y)                      # attention
        dQKV = att_back(lin_back(dX, P[n + 'wo']), QKV, weights, spans, D, H)
        G[n + 'qkv'] = grad_w(dQKV, A1)
        d1, G[n + 'ln1'] = ln_back(lin_back(dQKV, P[n + 'qkv']), c1, P[n + 'ln1'])
        dX = add_rows(dX, d1)
    G['wpe'] = [[0.0] * D for _ in wpe]                  # embeddings: every token passes its gradient to its two rows
    for t, p, d in zip(toks, pos, dX):
        G['wte'][t] = list(map(add, G['wte'][t], d))
        G['wpe'][p] = list(map(add, G['wpe'][p], d))
    return loss, len(targets), correct, G


def start_worker() -> None:
    """Runs once in every worker process. No garbage collector (there are no reference cycles here, it would only cost
    time), and Ctrl+C is left to the main process, which then stops cleanly."""
    gc.disable()
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def work(task: tuple[bytes, dict[str, int], list[Seq], bool]) -> Pass:
    """Runs in a worker process: one group of sequences."""
    blob, cfg, seqs, backward = task
    return group_pass(pickle.loads(blob), cfg, seqs, backward)


def split(seqs: list[Seq], n: int = SHARDS) -> list[list[Seq]]:
    """Cuts a batch into n groups with about the same number of tokens (longest sequences first)."""
    groups: list[list[Seq]] = [[] for _ in range(n)]
    load = [0] * n
    for s in sorted(seqs, key=lambda s: -len(s[0])):
        i = load.index(min(load))
        groups[i].append(s)
        load[i] += len(s[0])
    return [g for g in groups if g]


def run(pool: ProcessPool | None, P: Params, cfg: dict[str, int], seqs: list[Seq], backward: bool) -> Pass:
    """One pass over a batch, in parallel. The groups are summed in a fixed order, so the result does not depend
    on the number of processes."""
    blob = pickle.dumps(P, protocol=pickle.HIGHEST_PROTOCOL)
    tasks = [(blob, cfg, g, backward) for g in split(seqs)]
    results = pool.map(work, tasks, 1) if pool else [work(t) for t in tasks]
    loss, n, correct, G = 0.0, 0, 0, None
    for r in results:
        loss, n, correct = loss + r[0], n + r[1], correct + r[2]
        if r[3]:
            G = r[3] if G is None else {k: add_rows(G[k], m) for k, m in r[3].items()}
    return loss, n, correct, G


def next_batch(st: dict[str, Any], train_seqs: list[Seq], tokens: int) -> tuple[list[Seq], int]:
    """A batch: the next sequences of the shuffled data until the token budget is reached; the data are shuffled again
    when they run out. st holds the order (perm), the place in it (pos) and the generator (rng). train_torch.py takes
    its batches from here too, so both backends see the data in the same order."""
    batch, n_tok = [], 0
    while n_tok < tokens:
        if st['pos'] >= len(st['perm']):
            st['rng'].shuffle(st['perm'])
            st['pos'] = 0
        s = train_seqs[st['perm'][st['pos']]]
        st['pos'] += 1
        batch.append(s)
        n_tok += len(s[0])
    return batch, n_tok


def learning_rate(step: int, steps: int, lr0: float) -> float:
    """Linear warm-up, then a cosine decay to 8% of the peak."""
    warm = steps // 10 + 1 if steps < 1500 else 150
    if step <= warm:
        return lr0 * step / warm
    return lr0 * (0.08 + 0.92 * 0.5 * (1.0 + cos(pi * (step - warm) / max(steps - warm, 1))))


def adamw(P: Params, G: Params, M: Params, V: Params, step: int, lr: float, scale: float) -> None:
    """One AdamW update. scale turns the summed gradient into the (clipped) mean gradient."""
    c1, c2 = 1.0 - B1 ** step, 1.0 - B2 ** step
    a, rc2 = lr / c1, 1.0 / sqrt(c2)
    for name, W in P.items():
        decay = lr * WD if name.split('.')[-1] in DECAY else 0.0
        Gm, Mm, Vm = G[name], M[name], V[name]
        for i, w in enumerate(W):
            g = [x * scale for x in Gm[i]]
            m = Mm[i] = [B1 * y + (1.0 - B1) * x for y, x in zip(Mm[i], g)]
            v = Vm[i] = [B2 * y + (1.0 - B2) * x * x for y, x in zip(Vm[i], g)]
            W[i] = [x - a * y / (sqrt(z) * rc2 + 1e-8) - decay * x for x, y, z in zip(w, m, v)]


# ---------- the training loop ----------
def train(a: argparse.Namespace) -> None:
    train_seqs, vocab, ctx = read_bin(os.path.join(OUT, 'train.bin'))
    val_seqs = read_bin(os.path.join(OUT, 'val.bin'))[0][:a.val]
    model_path, state_path, log_path = (os.path.join(OUT, a.name + ext) for ext in ('.json', '.state.pickle', '.log.csv'))
    if a.resume:                                         # the saved state holds everything needed to go on exactly
        with open(state_path, 'rb') as f:
            st = pickle.load(f)
        cfg, P = st.pop('cfg'), st.pop('P')
        a.steps, a.tokens, a.lr, a.every = st.pop('steps'), st.pop('tokens'), st.pop('lr'), st.pop('every')
        print('resumed %s at step %d of %d' % (a.name, st['step'], a.steps))
    else:
        cfg = {'V': vocab, 'C': ctx, 'D': a.width, 'L': a.layers, 'H': a.heads, 'F': 2 * a.width}
        P = init_params(cfg, a.seed)
        zeros = lambda: {k: [[0.0] * len(r) for r in m] for k, m in P.items()}
        st = {'step': 0, 'M': zeros(), 'V': zeros(), 'rng': Rng(a.seed + 1000), 'perm': list(range(len(train_seqs))),
              'pos': len(train_seqs), 'seen': 0, 'ema': 0.0, 'elapsed': 0.0}
        a.every = a.every or (50 if a.steps < 400 else 200)
        with open(log_path, 'w') as f:
            f.write('step,train_loss,val_loss,val_acc,lr,tokens_per_s,elapsed_s\n')
    print('model %d parameters; data %d sequences; %d steps of about %d tokens; %d processes'
          % (n_params(P), len(train_seqs), a.steps, a.tokens, a.procs), flush=True)
    gc.disable()                                         # no reference cycles here; the collector would only cost time
    pool = Pool(a.procs, initializer=start_worker) if a.procs > 1 else None
    try:
        loop(a, cfg, P, st, train_seqs, val_seqs, pool, model_path, state_path, log_path)
    finally:
        if pool:
            pool.terminate()
    print('done: %s' % model_path)


def loop(a: argparse.Namespace, cfg: dict[str, int], P: Params, st: dict[str, Any], train_seqs: list[Seq], val_seqs: list[Seq],
         pool: ProcessPool | None, model_path: str, state_path: str, log_path: str) -> None:
    every, t0, seen0 = a.every, time.time(), st['seen']
    for step in range(st['step'] + 1, a.steps + 1):
        batch, n_tok = next_batch(st, train_seqs, a.tokens)
        loss, n, _, G = run(pool, P, cfg, batch, True)
        assert G is not None                             # a backward pass returns gradients
        norm = sqrt(sum(sumprod(r, r) for m in G.values() for r in m)) / n
        lr = learning_rate(step, a.steps, a.lr)
        adamw(P, G, st['M'], st['V'], step, lr, (1.0 / norm if norm > 1.0 else 1.0) / n)       # clip the gradient at norm 1
        st['step'], st['seen'] = step, st['seen'] + n_tok
        st['ema'] = loss / n if step == 1 else 0.97 * st['ema'] + 0.03 * loss / n
        if step % 10 == 0 and step % every:
            speed = (st['seen'] - seen0) / (time.time() - t0)
            print('step %5d/%d  loss %.4f  %.0f tok/s  about %.0f min left' % (step, a.steps, st['ema'], speed, (a.steps - step) * a.tokens / speed / 60), flush=True)
        if step % every == 0 or step == a.steps or step == 1:
            vl, vn, vc, _ = run(pool, P, cfg, val_seqs, False)
            el = st['elapsed'] + time.time() - t0
            speed = (st['seen'] - seen0) / (time.time() - t0)
            print('step %5d/%d  loss %.4f  val %.4f  acc %.3f  lr %.2e  %.0f tok/s  %.0f s'
                  % (step, a.steps, st['ema'], vl / vn, vc / vn, lr, speed, el), flush=True)
            save(model_path, cfg, P, step=step, steps=a.steps, tokens_per_step=a.tokens, lr=a.lr, val_loss=vl / vn, val_acc=vc / vn)
            with open(state_path + '.tmp', 'wb') as f:     # the model, the optimizer and the place in the data
                pickle.dump(dict(st, elapsed=el, cfg=cfg, P=P, steps=a.steps, tokens=a.tokens, lr=a.lr, every=a.every), f,
                            protocol=pickle.HIGHEST_PROTOCOL)
            replace(state_path + '.tmp', state_path)
            with open(log_path, 'a') as f:
                f.write('%d,%.5f,%.5f,%.4f,%.6g,%.0f,%.1f\n' % (step, st['ema'], vl / vn, vc / vn, lr, speed, el))


def gradient_check(seqs: list[Seq], vocab: int, ctx: int) -> tuple[float, float, int, int, float]:
    """The backward pass against gradients measured by nudging single weights, on a tiny model whose weights are
    larger than at the start of training (a harder test). Returns the summed loss of the batch pass, the same loss
    computed token by token by model.py, the number of predicted tokens, the number of weights checked and the
    largest relative difference between the two gradients."""
    cfg = {'V': vocab, 'C': ctx, 'D': 16, 'L': 2, 'H': 2, 'F': 32}
    P, rng = init_params(cfg, 3), Rng(5)
    for m in P.values():
        for r in m:
            r[:] = [x + 0.1 * rng.normal() for x in r]
    loss, n, _, G = group_pass(P, cfg, seqs)
    assert G is not None
    step_loss = sum(Model(cfg, P).loss(*s) * (len(s[0]) - max(s[1], 1)) for s in seqs)
    worst, h = 0.0, 1e-5
    for name in P:
        for _ in range(6):
            i = int(rng.rnd() * len(P[name]))
            if name == 'wte':                            # only rows that these sequences use have a gradient
                i = rng.pick([t for s in seqs for t in s[0]])
            if name == 'wpe':
                i = i % 30
            j = int(rng.rnd() * len(P[name][i]))
            w = P[name][i][j]
            P[name][i][j] = w + h
            up = group_pass(P, cfg, seqs, False)[0]
            P[name][i][j] = w - h
            down = group_pass(P, cfg, seqs, False)[0]
            P[name][i][j] = w
            num, ana = (up - down) / (2 * h), G[name][i][j]
            worst = max(worst, abs(num - ana) / max(abs(num) + abs(ana), 1e-12))
    return loss, step_loss, n, 6 * len(P), worst


def check() -> None:
    """Gradient check (python -m tormer train --check) on short sequences of the validation data."""
    seqs, vocab, ctx = read_bin(os.path.join(OUT, 'val.bin'))
    loss, step_loss, n, weights, worst = gradient_check([s for s in seqs if len(s[0]) < 40][:6], vocab, ctx)
    print('loss of the batch pass %.10f, of the token-by-token pass in model.py %.10f' % (loss / n, step_loss / n))
    print('gradient check over %d weights: largest relative difference %.2e  (%s)'
          % (weights, worst, 'passed' if worst < 1e-5 and abs(loss - step_loss) < 1e-8 else 'FAILED'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='gradient check and stop')
    ap.add_argument('--resume', action='store_true', help='continue the run saved in out/<name>.state.pickle')
    ap.add_argument('--name', default='model', help='file name of the run in out/')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--tokens', type=int, default=2048, help='tokens per step')
    ap.add_argument('--lr', type=float, default=4e-3)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--val', type=int, default=300, help='validation sequences used during training')
    ap.add_argument('--every', type=int, default=0, help='measure and save every N steps (default 200)')
    ap.add_argument('--procs', type=int, default=min(SHARDS, os.cpu_count() or 1))
    args = ap.parse_args()
    try:
        check() if args.check else train(args)
    except KeyboardInterrupt:
        print('\ninterrupted. Continue from the last saved step with:  python -m tormer train --resume'
              + ('' if args.name == 'model' else ' --name ' + args.name))
