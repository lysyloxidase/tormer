"""The run records and their summary (roadmap 2.2, tools/seeds.py), on made-up records: nothing is trained here."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import seeds  # noqa: E402


def test_seeds_from_ranges_and_single_numbers():
    assert seeds.seeds_from(['1-3', '7']) == [1, 2, 3, 7]
    assert seeds.seeds_from([]) == []


def fake(seed, backend, exact, val):
    """A run record with the fields that the summary reads."""
    natural = {s: {'parse': 40, 'route': 40} for s in seeds.SETS}
    return {'id': seeds.run_id('base', backend, 'float32', seed), 'recipe': 'base', 'seed': seed, 'backend': backend,
            'dtype': 'float32', 'training': {'seconds': 120.0, 'val_loss': val, 'val_acc': 0.95},
            'evaluate': dict(natural, parse={'exact': exact, 'intent': 680}, kag={'match': 390, 'paraphrase': 4},
                             kagCF={'match': 320, 'paraphrase': 10}, rag={'model': 170, 'top1': 204})}


def test_the_summary_gives_the_median_and_the_range_of_each_group(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(seeds, 'RUNS', str(tmp_path))
    for r in (fake(1, 'torch-cuda', 670, 0.15), fake(2, 'torch-cuda', 660, 0.20), fake(3, 'torch-cuda', 676, 0.14),
              fake(1, 'python', 676, 0.144)):
        (tmp_path / (r['id'] + '.json')).write_text(json.dumps(r))
    seeds.summary('base')
    out = capsys.readouterr().out.splitlines()
    assert '  base, torch-cuda float32: 3 runs, seeds 1 2 3' in out
    row = next(line for line in out if line.startswith('held-out readings exact'))
    assert '670  [660, 676]' in row and '676  [676, 676]' in row
    assert '394  [394, 394]' in next(line for line in out if line.startswith('answer plans passing'))
    assert '0 of 3' in next(line for line in out if line.startswith('failing seeds'))


def test_a_seed_fails_when_fewer_than_half_of_the_altered_plans_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(seeds, 'RUNS', str(tmp_path))
    bad = fake(7, 'torch-cuda', 650, 0.21)
    bad['evaluate']['kagCF'] = {'match': 110, 'paraphrase': 4}
    for r in (fake(1, 'torch-cuda', 670, 0.15), bad):
        (tmp_path / (r['id'] + '.json')).write_text(json.dumps(r))
    seeds.summary(backend='torch-cuda')
    assert '1 of 2 (7)' in next(line for line in capsys.readouterr().out.splitlines() if line.startswith('failing seeds'))
