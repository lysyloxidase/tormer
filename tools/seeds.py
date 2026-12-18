"""TORmer, roadmap 2.2: several seeds of a recipe, a run record for each, and their median and range.

A run record, out/runs/<id>.json, holds what tells two runs apart and what is needed to repeat one: the code commit,
the configuration, the checksums of the data, the seed, the time and the losses of training, and the numbers of
evaluate.py. Every run is measured with the same tokenizer and the same trained search (out/retriever.json, from the
model of step 18), so only the transformer changes from run to run. The range of the seeds of a recipe is the yardstick
for every change to it (rule 4 of ROADMAP.md).

Run:  python tools/seeds.py 1-10                       train seeds 1 to 10 with train_torch (graphics card), measure each
                                                       with evaluate.py, record it, then print the summary
      python tools/seeds.py 4 7 --double --device cpu  other seeds, in float64 on the processor
      python tools/seeds.py 1-10 --recipe steps4000 --steps 4000     another recipe: it needs a name of its own
      python tools/seeds.py --record out/seed2.json --seed 2   measure and record a run trained before
      python tools/seeds.py --summary                  the median and the range of every number, per group of runs
      python tools/seeds.py --summary --recipe base --backend torch-cuda      only some groups
--recipe NAME names the recipe of the runs (default base, the recipe of step 18: 2,000 steps, learning rate 4e-3).
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

from tormer.paths import OUT, ROOT, data_checksums, digest

RUNS = os.path.join(OUT, 'runs')
SETS = ('natural_dev', 'natural_test', 'natural2', 'natural4', 'natural5', 'natural6')


def passed(r: dict[str, Any], part: str) -> int:
    """Sentences that pass the plan check: word for word, or reworded with the same facts."""
    e = r['evaluate'][part]
    return e['match'] + e.get('paraphrase', 0)


FAILED = 183          # a seed fails when it passes fewer than half of the 366 plans with altered facts (roadmap 2.2)
NUMBERS: list[tuple[str, str, Callable[[dict[str, Any]], Any]]] = [
    ('validation loss', '%.4f', lambda r: r['training']['val_loss']),
    ('validation accuracy', '%.3f', lambda r: r['training']['val_acc']),
    ('minutes of training', '%.1f', lambda r: r['training']['seconds'] / 60 if r['training'].get('seconds') else None),
    ('held-out readings exact (of 700)', '%d', lambda r: r['evaluate']['parse']['exact']),
    ('held-out intent right (of 700)', '%d', lambda r: r['evaluate']['parse']['intent']),
    ('answer plans passing the check (of 409)', '%d', lambda r: passed(r, 'kag')),
    ('plans with altered facts passing (of 366)', '%d', lambda r: passed(r, 'kagCF')),
    ('passage sentence, the model alone (of 345)', '%d', lambda r: r['evaluate']['rag']['model']),
    ('passage found first (of 345)', '%d', lambda r: r['evaluate']['rag']['top1']),
    ('hand-written questions read right (of 304)', '%d', lambda r: sum(r['evaluate'][s]['parse'] for s in SETS)),
    ('hand-written right answer routes (of 304)', '%d', lambda r: sum(r['evaluate'][s]['route'] for s in SETS)),
]


def seeds_from(words: list[str]) -> list[int]:
    """'1-3' '7' -> [1, 2, 3, 7]."""
    out: list[int] = []
    for w in words:
        a, _, b = w.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_id(recipe: str, backend: str, dtype: str, seed: int) -> str:
    return '%s-%s-%s-s%d' % (recipe, backend, dtype, seed)


def commit() -> str:
    """The code commit, with +changes when files tracked by git differ from it."""
    try:
        git = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return git('rev-parse', '--short', 'HEAD') + ('+changes' if git('status', '--porcelain', '--untracked-files=no') else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def evaluate(model_path: str) -> dict[str, Any]:
    """evaluate.py --final on a model; its numbers, without the example sentences."""
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'evaluation', 'evaluate.py'), model_path, '--final'], cwd=ROOT,
                       env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if p.returncode:
        raise SystemExit('evaluate.py failed on %s:\n%s' % (model_path, p.stderr[-2000:]))
    with open(os.path.join(OUT, 'eval.json'), encoding='utf-8') as f:
        res: dict[str, Any] = json.load(f)
    for part in res.values():
        part.pop('examples', None)
        part.pop('fails', None)
    return res


def log_rows(model_path: str) -> list[dict[str, str]]:
    """The rows of the training log next to a model (out/<name>.log.csv): one for every measurement."""
    path = model_path[:-len('.json')] + '.log.csv'
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def curve(model_path: str) -> list[list[float]]:
    """step, training loss, validation loss and validation accuracy at every measurement of the run."""
    return [[int(r['step']), float(r['train_loss']), float(r['val_loss']), float(r['val_acc'])] for r in log_rows(model_path)]


def record(model_path: str, seed: int, recipe: str, training: dict[str, Any], trained_here: bool) -> dict[str, Any]:
    """Measures a model and writes its run record; returns the record."""
    with open(model_path, encoding='utf-8') as f:
        model = json.load(f)
    backend = model.get('backend', 'python')             # python (train.py), torch-cuda or torch-cpu
    if backend == 'torch':
        backend += '-cuda' if model.get('device', '').startswith('graphics card') else '-cpu'
    dtype = model.get('dtype', 'float64')
    t0 = time.time()
    numbers = evaluate(model_path)
    rec = {'id': run_id(recipe, backend, dtype, seed), 'recipe': recipe, 'seed': seed,
           'recorded': time.strftime('%Y-%m-%d %H:%M'), 'commit': commit(), 'trained with this commit': trained_here,
           'backend': backend, 'dtype': dtype, 'device': model.get('device', 'processor (train.py)'),
           'config': dict(model['config'], steps=model.get('steps'), tokens_per_step=model.get('tokens_per_step'), lr=model.get('lr')),
           'data': data_checksums(), 'retriever.json': digest(os.path.join(OUT, 'retriever.json')),
           'environment': {'python': platform.python_version(), 'system': platform.platform(), 'torch': training.get('torch')},
           'model': {'file': os.path.relpath(model_path, ROOT).replace(os.sep, '/'), 'sha256': digest(model_path)},
           'training': {k: training.get(k) for k in ('seconds', 'tokens_per_s', 'loss', 'val_loss', 'val_acc')},
           'curve': curve(model_path), 'evaluate': numbers}
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, rec['id'] + '.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(rec, f, indent=1)
    row = {name: fn(rec) for name, _, fn in NUMBERS}
    print('  measured in %.0f s: held-out %d, plans %d, altered %d, hand-written read %d, routes %d  ->  out/runs/%s.json'
          % (time.time() - t0, row['held-out readings exact (of 700)'], row['answer plans passing the check (of 409)'],
             row['plans with altered facts passing (of 366)'], row['hand-written questions read right (of 304)'],
             row['hand-written right answer routes (of 304)'], rec['id']), flush=True)
    return rec


def record_existing(model_path: str, seed: int | None, recipe: str) -> None:
    """Records a run trained before, by train.py or train_torch: its numbers come from the model file and its log."""
    with open(model_path, encoding='utf-8') as f:
        model = {k: v for k, v in json.load(f).items() if k != 'params'}
    seed = seed if seed is not None else model.get('seed')
    if seed is None:
        raise SystemExit('%s does not say its seed: give it with --seed' % model_path)
    rows = log_rows(model_path)
    log = rows[-1] if rows else {}
    training = {'seconds': float(log['elapsed_s']) if log else None, 'tokens_per_s': float(log['tokens_per_s']) if log else None,
                'loss': float(log['train_loss']) if log else None, 'val_loss': model.get('val_loss'), 'val_acc': model.get('val_acc')}
    print('seed %d: %s, trained before' % (seed, model_path), flush=True)
    record(model_path, seed, recipe, training, False)


def train_and_record(seed: int, a: argparse.Namespace) -> None:
    from tormer.training import train_torch as TT  # PyTorch only when a run is trained here
    dtype = 'float64' if a.double else 'float32'
    name = run_id(a.recipe, 'torch-' + TT.device_for(a.device)[0].type, dtype, seed)
    t = argparse.Namespace(steps=a.steps, tokens=2048, lr=a.lr, width=64, layers=3, heads=4, seed=seed, val=300, every=0,
                           device=a.device, double=a.double, save=True, name=name, quiet=True)
    print('\nseed %d' % seed, flush=True)
    info = TT.train(t)
    print('  trained in %.1f min: validation loss %.4f, accuracy %.3f' % (info['seconds'] / 60, info['val_loss'], info['val_acc']),
          flush=True)
    record(info['model'], seed, a.recipe, info, True)


def summary(recipe: str | None = None, backend: str | None = None) -> None:
    """The median and the range of every number, for each group of runs (recipe, backend, precision), and the seeds that
    fail (fewer than half of the plans with altered facts pass the check)."""
    recs = []
    for f in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        if f.endswith('.json'):
            with open(os.path.join(RUNS, f), encoding='utf-8') as fh:
                recs.append(json.load(fh))
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(recs, key=lambda r: r['seed']):
        if (recipe is None or r['recipe'] == recipe) and (backend is None or r['backend'] == backend):
            groups.setdefault('%s, %s %s' % (r['recipe'], r['backend'], r['dtype']), []).append(r)
    if not groups:
        print('no run records in out/runs/')
        return
    print('\nmedian and range [lowest, highest] over the seeds of each group:')
    for g, rs in groups.items():
        print('  %s: %d runs, seeds %s' % (g, len(rs), ' '.join(str(r['seed']) for r in rs)))
    print('\n%-44s' % '' + ''.join('%-28s' % g[:27] for g in groups))
    for name, fmt, fn in NUMBERS:
        cells = []
        for rs in groups.values():
            xs = [x for x in (fn(r) for r in rs) if x is not None]
            cells.append(((fmt + '  [' + fmt + ', ' + fmt + ']') % (statistics.median(xs), min(xs), max(xs))) if xs else '-')
        print('%-44s' % name + ''.join('%-28s' % c for c in cells))
    cells = []
    for rs in groups.values():
        bad = [r['seed'] for r in rs if passed(r, 'kagCF') < FAILED]
        cells.append('%d of %d%s' % (len(bad), len(rs), ' (%s)' % ' '.join(map(str, bad)) if bad else ''))
    print('%-44s' % 'failing seeds (altered plans < 183)' + ''.join('%-28s' % c for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser(description='Train several seeds with train_torch, record and summarise them.')
    ap.add_argument('seeds', nargs='*', help='seeds to train, such as 1-10 or 4 7')
    ap.add_argument('--recipe', help='the name of the recipe (default base: the recipe of step 18); with --summary, only this recipe')
    ap.add_argument('--steps', type=int, default=2000, help='training steps (base: 2000)')
    ap.add_argument('--lr', type=float, default=4e-3, help='peak learning rate (base: 4e-3)')
    ap.add_argument('--backend', help='with --summary, only this backend: python, torch-cpu or torch-cuda')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    ap.add_argument('--double', action='store_true', help='float64 instead of float32')
    ap.add_argument('--record', metavar='MODEL', help='measure and record a model trained before, such as out/seed2.json')
    ap.add_argument('--seed', type=int, help='the seed of the model given with --record, when its file does not say it')
    ap.add_argument('--summary', action='store_true', help='only print the median and the range of the records')
    a = ap.parse_args()
    if a.summary and not a.seeds and not a.record:
        summary(a.recipe, a.backend)
        return
    if (a.steps, a.lr) != (2000, 4e-3) and a.recipe in (None, 'base'):
        raise SystemExit('Another number of steps or learning rate is another recipe: give it a name with --recipe.')
    a.recipe = a.recipe or 'base'
    if a.record:
        record_existing(a.record, a.seed, a.recipe)
    for s in seeds_from(a.seeds):
        train_and_record(s, a)
    if a.seeds:
        summary(a.recipe)


if __name__ == '__main__':
    main()
