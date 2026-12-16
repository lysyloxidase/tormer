"""The decision records (docs/adr/): every threshold and switch of the engine names one, and every record that the
code or the documents name exists (roadmap 0.6)."""
import inspect
import os
import re

from tormer.engine import Engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADR = os.path.join(ROOT, 'docs', 'adr')
NAMED = re.compile(r'\b(\d{3})-[a-z0-9-]+\.md\b')


def records():
    return {f[:3]: f for f in os.listdir(ADR) if NAMED.fullmatch(f)}


def test_every_switch_of_the_engine_names_its_record():
    switches = [p for p in inspect.signature(Engine.__init__).parameters if p not in ('self', 'model', 'tok_def', 'kb')]
    lines = {line.split()[0]: line for line in inspect.getdoc(Engine).splitlines() if line.strip()}
    have = records()
    for name in switches:
        assert name in lines, 'the docstring of Engine does not list %s' % name
        found = NAMED.search(lines[name])
        assert found and have.get(found.group(1)) == found.group(0), '%s names no existing record' % name


def test_every_record_named_exists():
    have, named = records(), set()
    for top in ('src', 'evaluation', 'tools', 'tests', 'docs'):
        for d, _, files in os.walk(os.path.join(ROOT, top)):
            for f in files:
                if f.endswith(('.py', '.md')):
                    with open(os.path.join(d, f), encoding='utf-8') as fh:
                        named |= {m.group(0) for m in NAMED.finditer(fh.read())}
    for f in ('README.md', 'ROADMAP.md'):
        with open(os.path.join(ROOT, f), encoding='utf-8') as fh:
            named |= {m.group(0) for m in NAMED.finditer(fh.read())}
    missing = sorted(n for n in named if have.get(n[:3]) != n)
    assert not missing, 'named but missing: ' + ', '.join(missing)
    assert {'001', '002', '003', '004', '005', '006', '007'} <= set(have)
