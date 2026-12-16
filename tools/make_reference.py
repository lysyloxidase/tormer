"""TORmer, roadmap item 0.2: a reference of every measurement, so that a later change can be checked against it.

Run:  python tools/make_reference.py step18                   runs evaluate.py and five checks, writes reference/step18/
      python tools/make_reference.py --compare step18 check   compares two references
It takes a few minutes. Outputs are saved as UTF-8 whatever the console uses; when two references are compared,
durations ("45 s") are left out, everything else must match.
"""
import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, 'reference')
RUNS = [('evaluate', ['evaluation/evaluate.py', '--final', '--reveal']),
        ('check_wording', ['evaluation/check_wording.py']),
        ('check_text', ['evaluation/check_text.py']),
        ('check_passive', ['evaluation/check_passive.py']),
        ('check_signs', ['evaluation/check_signs.py']),
        ('check_search', ['evaluation/check_search.py', '--reveal'])]
MODEL_FILES = ('model.json', 'retriever.json', 'tokenizer.json')
DURATION = re.compile(r'\b\d+(?:\.\d+)?\s?(?:s|ms|min)\b')


def digest(path):
    """The first 16 hex digits of the file's SHA-256."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:16]


def make(name):
    out = os.path.join(REF, name)
    if os.path.exists(out):
        sys.exit('reference/%s already exists: choose another name, or delete it first' % name)
    os.makedirs(out)
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    t0 = time.time()
    for label, args in RUNS:
        t = time.time()
        p = subprocess.run([sys.executable] + args, cwd=ROOT, env=env, capture_output=True,
                           text=True, encoding='utf-8', errors='replace')
        with open(os.path.join(out, label + '.txt'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(p.stdout)
            if p.stderr.strip():
                f.write('\n--- stderr ---\n' + p.stderr)
        print('  %-14s %s (%.0f s)' % (label, 'done' if p.returncode == 0 else 'FAILED, exit code %d' % p.returncode,
                                       time.time() - t), flush=True)
        if label == 'evaluate' and os.path.exists(os.path.join(ROOT, 'out', 'eval.json')):
            shutil.copyfile(os.path.join(ROOT, 'out', 'eval.json'), os.path.join(out, 'eval.json'))
    code = sorted(os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, '/')
                  for top in ('src', 'evaluation', 'tools') for d, _, files in os.walk(os.path.join(ROOT, top))
                  for f in files if f.endswith('.py'))
    manifest = {'made': time.strftime('%Y-%m-%d %H:%M'), 'python': platform.python_version(),
                'code': {f: digest(os.path.join(ROOT, f)) for f in code},
                'model': {f: digest(os.path.join(ROOT, 'out', f)) for f in MODEL_FILES
                          if os.path.exists(os.path.join(ROOT, 'out', f))}}
    with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
    print('reference/%s written (%.0f s)' % (name, time.time() - t0))


def lines(path):
    with open(path, encoding='utf-8') as f:
        return [DURATION.sub('<time>', line.rstrip('\n')) for line in f]


def compare(a, b):
    da, db = os.path.join(REF, a), os.path.join(REF, b)
    for d in (da, db):
        if not os.path.isdir(d):
            sys.exit('there is no reference/%s' % os.path.basename(d))
    same = True
    for label, _ in RUNS:
        fa, fb = os.path.join(da, label + '.txt'), os.path.join(db, label + '.txt')
        if not (os.path.exists(fa) and os.path.exists(fb)):
            print('  %-14s missing in one of the two' % label)
            same = False
            continue
        la, lb = lines(fa), lines(fb)
        if la == lb:
            print('  %-14s same' % label)
            continue
        same = False
        diff = list(difflib.unified_diff(la, lb, a, b, lineterm='', n=0))
        changed = sum(1 for d in diff if d[:1] in '+-' and d[:3] not in ('+++', '---'))
        print('  %-14s DIFFERENT (%d lines)' % (label, changed))
        for d in diff[2:22]:
            print('      ' + d)
    ja, jb = os.path.join(da, 'eval.json'), os.path.join(db, 'eval.json')
    if os.path.exists(ja) and os.path.exists(jb):
        with open(ja, encoding='utf-8') as f:
            ea = json.load(f)
        with open(jb, encoding='utf-8') as f:
            eb = json.load(f)
        print('  %-14s %s' % ('eval.json', 'same' if ea == eb else 'DIFFERENT'))
        same = same and ea == eb
    print('\nThe outputs are the same.' if same else '\nThe outputs differ (see above).')
    return same


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == '--compare':
        sys.exit(0 if compare(args[1], args[2]) else 1)
    if len(args) == 1 and not args[0].startswith('-'):
        make(args[0])
    else:
        sys.exit(__doc__)
