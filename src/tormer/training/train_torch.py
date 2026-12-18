"""TORmer, roadmap 2.1: the training of train.py once more, in PyTorch, so that it can run on a graphics card.

Everything that decides the result is the same as in train.py: the model of model.py, the starting weights of
init_params, the batches in the same order (train.next_batch), the loss on the answer part only, the gradient clipped at
norm 1, AdamW with the same constants and the same learning-rate schedule. Only the arithmetic differs. PyTorch adds
numbers up in another order: in float32 on the graphics card, or in float64 on the processor, which is how this file
is checked against train.py. The result is out/<name>.json in the format of train.py, so the engine goes on answering
in pure Python. PyTorch is used here and nowhere else (ADR-001: a second training backend).

Run:  python -m tormer train_torch --check              against train.py, float64 on the processor (a few minutes)
      python -m tormer train_torch                      a full run: out/torch.json, on the graphics card if there is one
      python -m tormer train_torch --seed 2 --name torch2
      python -m tormer train_torch --rope --steps 4000 --name rope1      an architecture variant (roadmap 2.4)
Options as in train.py (--steps, --tokens, --lr, --width, --layers, --heads, --seed, --val, --every, --name), and
--device cpu or cuda, --double (float64 instead of float32). There is no --resume: a run takes minutes.
--rope, --rms and --swiglu switch on the variants of the architecture (model.py, docs/adr/011-architecture-switches.md). New components are trained
with this backend only (ADR-010); model.py runs them when the engine answers.
"""
import argparse
import json
import os
import time
import warnings
from collections.abc import Callable
from math import sqrt, sumprod
from multiprocessing import Pool
from typing import Any

from tormer.knowledge.base import Rng, read_bin
from tormer.model.model import ARCH, EPS, GELU_C, Params, arch_name, ffn_width, init_params, rope_tables, save
from tormer.paths import OUT, ROOT
from tormer.training import train as T

with warnings.catch_warnings():                          # torch warns when NumPy is missing; nothing here needs it
    warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
    import torch

REFERENCE = os.path.join(ROOT, 'tests', 'data', 'train_reference.json')


def layer_norm(x: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """As train.ln_fwd: mean 0 and variance 1 over the last axis, then gain (row 0) and bias (row 1)."""
    c = x - x.mean(-1, keepdim=True)
    return c * (1.0 / torch.sqrt((c * c).mean(-1, keepdim=True) + EPS)) * gb[0] + gb[1]


def rms_norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """As model.rms_norm: mean square 1 over the last axis, then the gain (the norm's only row)."""
    return x * (1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)) * g[0]


def gelu(h: torch.Tensor) -> torch.Tensor:
    return 0.5 * h * (1.0 + torch.tanh(GELU_C * (h + 0.044715 * h * h * h)))


class Net:
    """The parameters as tensors, with AdamW's two running means, and the forward pass of train.group_pass for a whole
    batch at once. The sequences are padded to the same length, which changes nothing: a token looks only at the tokens
    before it, and the padding comes after the last one."""

    def __init__(self, P: Params, cfg: dict[str, int], device: torch.device, dtype: torch.dtype) -> None:
        self.cfg, self.device, self.dtype = cfg, device, dtype
        self.W = {k: torch.tensor(m, dtype=dtype, device=device, requires_grad=True) for k, m in P.items()}
        self.m = {k: torch.zeros_like(w) for k, w in self.W.items()}
        self.v = {k: torch.zeros_like(w) for k, w in self.W.items()}
        self.rope, self.rms, self.swiglu = (bool(cfg.get(k)) for k in ARCH)
        self.norm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = rms_norm if self.rms else layer_norm
        if self.rope:
            self.cos, self.sin = (torch.tensor(t, dtype=dtype, device=device) for t in rope_tables(cfg['C'], cfg['D'] // cfg['H']))

    def rotate(self, z: torch.Tensor) -> torch.Tensor:
        """model.Model.rotate for all heads and positions at once: z is batch x heads x positions x dh."""
        B, H, width, dh = z.shape
        pairs = z.reshape(B, H, width, dh // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        c, s = self.cos[:width], self.sin[:width]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).reshape(B, H, width, dh)

    def tensors(self, seqs: list[T.Seq]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """The tokens of a batch, padded, and the rows that predict a token: token t predicts token t + 1, and only the
        answer part counts, as in train.group_pass."""
        width = max(len(s) for s, _ in seqs) - 1
        toks = [s[:-1] + [0] * (width + 1 - len(s)) for s, _ in seqs]
        rows = [(b, t, s[t + 1]) for b, (s, astart) in enumerate(seqs) for t in range(max(astart - 1, 0), len(s) - 1)]
        b, t, target = zip(*rows)
        as_long: Callable[[Any], torch.Tensor] = lambda x: torch.tensor(x, dtype=torch.long, device=self.device)
        return as_long(toks), as_long(b), as_long(t), as_long(target), len(rows)

    def forward(self, seqs: list[T.Seq]) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Sum of the losses, number of right predictions (both as tensors) and number of predicted tokens."""
        W, D, H = self.W, self.cfg['D'], self.cfg['H']
        toks, b, t, target, n = self.tensors(seqs)
        B, width = toks.shape
        dh = D // H
        x = W['wte'][toks] if self.rope else W['wte'][toks] + W['wpe'][:width]
        causal = torch.ones(width, width, dtype=torch.bool, device=self.device).tril()
        for layer in range(self.cfg['L']):
            p = 'l%d.' % layer
            q, k, v = (z.view(B, width, H, dh).transpose(1, 2) for z in (self.norm(x, W[p + 'ln1']) @ W[p + 'qkv'].T).split(D, -1))
            if self.rope:
                q, k = self.rotate(q), self.rotate(k)
            scores = (q @ k.transpose(-1, -2)) * (1.0 / sqrt(dh))
            y = torch.softmax(scores.masked_fill(~causal, float('-inf')), dim=-1) @ v
            x = x + y.transpose(1, 2).reshape(B, width, D) @ W[p + 'wo'].T
            a = self.norm(x, W[p + 'ln2'])
            if self.swiglu:
                x = x + (torch.nn.functional.silu(a @ W[p + 'w1'].T) * (a @ W[p + 'w3'].T)) @ W[p + 'w2'].T
            else:
                x = x + gelu(a @ W[p + 'w1'].T) @ W[p + 'w2'].T
        s = self.norm(x, W['lnf'])[b, t] @ W['wte'].T            # the scores of the rows that predict a token
        right = s[torch.arange(n, device=self.device), target]
        return (torch.logsumexp(s, dim=1) - right).sum(), (right == s.max(dim=1).values).sum(), n

    def evaluate(self, seqs: list[T.Seq], group: int = 50) -> tuple[float, int, int]:
        """Loss sum, predicted tokens and right ones over many sequences, a group at a time, without gradients."""
        loss, n, right = 0.0, 0, 0
        with torch.no_grad():
            for i in range(0, len(seqs), group):
                ls, r, k = self.forward(seqs[i:i + group])
                loss, n, right = loss + float(ls), n + k, right + int(r)
        return loss, n, right

    def gradients(self, seqs: list[T.Seq]) -> tuple[float, int]:
        """Forward and backward pass. Leaves the summed gradient in .grad of every matrix; returns the loss sum and the
        number of predicted tokens."""
        for w in self.W.values():
            w.grad = None
        loss, _, n = self.forward(seqs)
        loss.backward()
        return float(loss.detach()), n

    def adamw(self, step: int, lr: float, n: int) -> None:
        """train.adamw, with the clipping of train.loop: the summed gradient becomes the mean gradient, scaled down to
        norm 1 when it is longer. Every operation comes in the same order as in train.py."""
        with torch.no_grad():
            grads = {k: w.grad for k, w in self.W.items() if w.grad is not None}
            norm = torch.sqrt(torch.stack([(g * g).sum() for g in grads.values()]).sum()) / n
            scale = torch.where(norm > 1.0, 1.0 / norm, torch.ones_like(norm)) / n
            c1, c2 = 1.0 - T.B1 ** step, 1.0 - T.B2 ** step
            a, rc2 = lr / c1, 1.0 / sqrt(c2)
            for name, w in self.W.items():
                decay = lr * T.WD if name.split('.')[-1] in T.DECAY else 0.0
                g = grads[name] * scale
                m = self.m[name] = T.B1 * self.m[name] + (1.0 - T.B1) * g
                v = self.v[name] = T.B2 * self.v[name] + (1.0 - T.B2) * g * g
                w.copy_(w - a * m / (torch.sqrt(v) * rc2 + 1e-8) - decay * w)

    def params(self) -> Params:
        return {k: w.detach().to('cpu', torch.float64).tolist() for k, w in self.W.items()}


def device_for(name: str) -> tuple[torch.device, str]:
    """The device, set up for reproducible arithmetic: no TF32 shortcuts on the graphics card, and deterministic
    kernels where PyTorch has them (a warning where it has none). Also a short description of the device."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')      # needed for deterministic matrix products on CUDA
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if name == 'cuda' or name == 'auto' and torch.cuda.is_available():
        return torch.device('cuda'), 'graphics card ' + torch.cuda.get_device_name(0)
    return torch.device('cpu'), 'processor, %d threads' % torch.get_num_threads()


def train(a: argparse.Namespace, record: Callable[[str], None] | None = None, until: int | None = None) -> dict[str, Any]:
    """A training run as train.loop does it, with the same printed lines (a.quiet: only those with a measurement).
    record() gets the part of each line that does not depend on the speed of the computer; until stops the run early
    (for the tests), with the schedule unchanged. Returns the run's last numbers and where it ran."""
    train_seqs, vocab, ctx = read_bin(os.path.join(OUT, 'train.bin'))
    val_seqs = read_bin(os.path.join(OUT, 'val.bin'))[0][:a.val]
    device, where = device_for(a.device)
    cfg = {'V': vocab, 'C': ctx, 'D': a.width, 'L': a.layers, 'H': a.heads, 'F': 2 * a.width}
    cfg |= {k: 1 for k in ARCH if getattr(a, k, False)}
    cfg['F'] = ffn_width(cfg)
    net = Net(init_params(cfg, a.seed), cfg, device, torch.float64 if a.double else torch.float32)
    dtype = str(net.dtype).replace('torch.', '')
    st: dict[str, Any] = {'rng': Rng(a.seed + 1000), 'perm': list(range(len(train_seqs))), 'pos': len(train_seqs)}
    every = a.every or (50 if a.steps < 400 else 200)
    model_path, log_path = (os.path.join(OUT, a.name + ext) for ext in ('.json', '.log.csv'))
    if a.save:
        with open(log_path, 'w') as f:
            f.write('step,train_loss,val_loss,val_acc,lr,tokens_per_s,elapsed_s\n')
    arch = '' if arch_name(cfg) == 'base' else ' (%s; feed-forward width %d)' % (arch_name(cfg), cfg['F'])
    print('model %d parameters%s; data %d sequences; %d steps of about %d tokens; seed %d; %s, %s'
          % (sum(w.numel() for w in net.W.values()), arch, len(train_seqs), a.steps, a.tokens, a.seed, where, dtype), flush=True)
    t0, seen, ema = time.time(), 0, 0.0
    for step in range(1, a.steps + 1):
        batch, n_tok = T.next_batch(st, train_seqs, a.tokens)
        loss, n = net.gradients(batch)
        lr = T.learning_rate(step, a.steps, a.lr)
        net.adamw(step, lr, n)
        seen += n_tok
        ema = loss / n if step == 1 else 0.97 * ema + 0.03 * loss / n
        speed = seen / (time.time() - t0)
        if step % 10 == 0 and step % every:
            if not getattr(a, 'quiet', False):
                print('step %5d/%d  loss %.4f  %.0f tok/s  about %.0f min left'
                      % (step, a.steps, ema, speed, (a.steps - step) * a.tokens / speed / 60), flush=True)
            if record:
                record('step %d loss %.4f' % (step, ema))
        if step % every == 0 or step == a.steps or step == 1:
            vl, vn, vc = net.evaluate(val_seqs)
            el = time.time() - t0
            print('step %5d/%d  loss %.4f  val %.4f  acc %.3f  lr %.2e  %.0f tok/s  %.0f s'
                  % (step, a.steps, ema, vl / vn, vc / vn, lr, speed, el), flush=True)
            if record:
                record('step %d loss %.4f val %.4f acc %.3f lr %.2e' % (step, ema, vl / vn, vc / vn, lr))
            if a.save:
                save(model_path, cfg, net.params(), step=step, steps=a.steps, tokens_per_step=a.tokens, lr=a.lr, val_loss=vl / vn,
                     val_acc=vc / vn, backend='torch', device=where, dtype=dtype, seed=a.seed)
                with open(log_path, 'a') as f:
                    f.write('%d,%.5f,%.5f,%.4f,%.6g,%.0f,%.1f\n' % (step, ema, vl / vn, vc / vn, lr, speed, el))
        if until and step >= until:
            break
    if a.save:
        print('done: %s' % model_path)
    return {'seconds': el, 'tokens_per_s': speed, 'loss': ema, 'val_loss': vl / vn, 'val_acc': vc / vn, 'device': where,
            'dtype': dtype, 'torch': torch.__version__, 'model': model_path}


def one_step(seed: int, procs: int) -> dict[str, float]:
    """The first batch of a run, once through train.py and once through this file in float64: the loss, the gradient of
    every matrix and every weight after one AdamW step. Returns the largest relative differences."""
    train_seqs, vocab, ctx = read_bin(os.path.join(OUT, 'train.bin'))
    cfg = {'V': vocab, 'C': ctx, 'D': 64, 'L': 3, 'H': 4, 'F': 128}
    st: dict[str, Any] = {'rng': Rng(seed + 1000), 'perm': list(range(len(train_seqs))), 'pos': len(train_seqs)}
    batch, _ = T.next_batch(st, train_seqs, 2048)
    P = init_params(cfg, seed)
    net = Net(P, cfg, torch.device('cpu'), torch.float64)
    if procs > 1:
        with Pool(procs, initializer=T.start_worker) as pool:
            loss, n, _, G = T.run(pool, P, cfg, batch, True)
    else:
        loss, n, _, G = T.run(None, P, cfg, batch, True)
    assert G is not None
    t_loss, t_n = net.gradients(batch)
    worst = lambda A, B: max(abs(x - y) for ra, rb in zip(A, B) for x, y in zip(ra, rb)) / max(abs(y) for rb in B for y in rb)
    grads = {k: w.grad.tolist() for k, w in net.W.items() if w.grad is not None}
    norm = sqrt(sum(sumprod(r, r) for m in G.values() for r in m)) / n
    lr = T.learning_rate(1, 2000, 4e-3)
    zeros = lambda: {k: [[0.0] * len(r) for r in m] for k, m in P.items()}
    T.adamw(P, G, zeros(), zeros(), 1, lr, (1.0 / norm if norm > 1.0 else 1.0) / n)
    net.adamw(1, lr, t_n)
    after = net.params()
    return {'loss': abs(t_loss - loss) / abs(loss), 'tokens': float(t_n != n), 'gradients': max(worst(grads[k], G[k]) for k in P),
            'weights': max(worst(after[k], P[k]) for k in P)}


def check(a: argparse.Namespace, seed: int = 2) -> bool:
    """Roadmap 2.1, the first validation, in float64 on the processor. (1) One step on the same batch as train.py: the
    loss, the gradients and the weights must agree to rounding (1e-12). (2) A whole run of seed 2: the lines it prints
    must be those that train.py printed (tests/data/train_reference.json), at least for the first 400 steps."""
    print('one step with train.py and with PyTorch (train.py takes half a minute) ...', flush=True)
    d = one_step(seed, 1)              # one process: worker processes would each import torch again
    ok1 = d['tokens'] == 0 and max(d['loss'], d['gradients'], d['weights']) < 1e-12
    print('one step against train.py: loss %.1e, gradients %.1e, weights after AdamW %.1e  (%s)\n'
          % (d['loss'], d['gradients'], d['weights'], 'passed' if ok1 else 'FAILED'), flush=True)
    with open(REFERENCE, encoding='utf-8') as f:
        want = json.load(f)['runs'][str(seed)]
    got: list[str] = []
    a.seed, a.double, a.device, a.save = seed, True, 'cpu', False
    train(a, got.append)
    same = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
    last = int(want[same - 1].split()[1]) if same else 0
    ok2 = last >= 400
    print('\nprinted lines against train.py (seed %d): the same up to step %d, %d of %d lines  (%s)'
          % (seed, last, same, len(want), 'passed' if ok2 else 'FAILED'))
    if same < min(len(got), len(want)):
        print('  first difference:  %s\n  train.py printed:  %s' % (got[same], want[same]))
    return ok1 and ok2


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='check against train.py and stop')
    ap.add_argument('--name', default='torch', help='file name of the run in out/')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--tokens', type=int, default=2048, help='tokens per step')
    ap.add_argument('--lr', type=float, default=4e-3)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--val', type=int, default=300, help='validation sequences used during training')
    ap.add_argument('--every', type=int, default=0, help='measure and save every N steps (default 200)')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    ap.add_argument('--double', action='store_true', help='float64 instead of float32')
    ap.add_argument('--rope', action='store_true', help='rotary position embeddings instead of learned positions')
    ap.add_argument('--rms', action='store_true', help='RMSNorm instead of layer norm')
    ap.add_argument('--swiglu', action='store_true', help='SwiGLU instead of the GELU feed-forward block')
    args = ap.parse_args()
    args.save = True
    if args.check:
        raise SystemExit(0 if check(args) else 1)
    train(args)
