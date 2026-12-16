"""TORmer, step 1: the foundation. Loads the knowledge base (kb.py) and checks that it is consistent.
It also holds three small tools that later steps share: Obj (a dict read with dots), Rng (random numbers
that are the same on every computer) and the reader and writer of the training-data files.

Run:  python -m tormer.knowledge.base
"""
import math
import sys
from array import array
from collections.abc import MutableSequence, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

if sys.version_info < (3, 12):
    sys.exit('TORmer needs Python 3.12 or newer (it uses math.sumprod). This is Python %d.%d.' % sys.version_info[:2])
try:                                   # never let a console that lacks a character (an arrow, a Greek letter) stop a script
    sys.stdout.reconfigure(errors='replace')  # type: ignore[union-attr]
except Exception:
    pass
from tormer.knowledge import kb

T = TypeVar('T')


class Obj(dict):
    """A dict whose entries can be read and written as attributes (lf.x). A missing entry reads as None.
    The subclasses (LogicalForm, Plan, Answer) declare their fields for mypy, each with the type it has when it is set.
    mypy does not see the attribute access below, so a field that is not declared is an error for mypy."""

    if not TYPE_CHECKING:                                # at run time any name can be read and written
        def __getattr__(self, name: str) -> Any:
            return self.get(name)

        def __setattr__(self, name: str, value: Any) -> None:
            self[name] = value


@dataclass(slots=True)
class Entity:
    """A node of the knowledge graph, as written in kb.ENTITIES (the fields are explained at the top of kb.py)."""
    id: str
    l: str                                   # label
    t: str                                   # type
    k: str                                   # what kind of thing it is, in words
    d: str                                   # description
    al: list[str] | None = None              # other names
    qal: list[str] | None = None             # names accepted in questions only
    c: int | None = None                     # common noun
    pl: int | None = None                    # plural noun
    the: int | None = None                   # takes the definite article
    cs: int | None = None                    # this exact spelling is required
    lp: str | None = None                    # location phrase of a compartment
    vp: list[str] | None = None              # verbs used when something raises this entity
    vm: list[str] | None = None              # ... and lowers it


@dataclass(slots=True)
class Chunk:
    """A short passage written for this project (kb.CHUNKS)."""
    id: str
    sec: str
    refs: list[str]
    t: str


@dataclass(slots=True)
class Ref:
    """A source paper (kb.REFS); read says how it was read: full text, abstract or title only."""
    key: str
    year: int
    journal: str
    read: str
    pmid: str
    doi: str
    title: str
    first: str | None = None
    pmc: str | None = None
    notice: str | None = None


class KB:
    entities = [Entity(**e) for e in kb.ENTITIES]
    edges = kb.EDGES            # (subject, relation, object, options)
    chunks = [Chunk(**c) for c in kb.CHUNKS]
    refs = [Ref(**r) for r in kb.REFS]
    mech = kb.MECH
    type_names = kb.TYPE_NAMES
    by_id = {e.id: e for e in entities}


class Rng:
    """A small random number generator (mulberry32). Python's own generator would do, but this one gives the
    same numbers on every Python version, so your data and your starting weights are the same as everybody else's."""

    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFF

    def rnd(self) -> float:
        self.s = (self.s + 0x6D2B79F5) & 0xFFFFFFFF
        a = self.s
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        return (t ^ (t >> 14)) / 4294967296

    def pick(self, a: Sequence[T]) -> T:
        return a[int(self.rnd() * len(a))]

    def chance(self, p: float) -> bool:
        return self.rnd() < p

    def shuffle(self, a: MutableSequence[T]) -> MutableSequence[T]:
        for i in range(len(a) - 1, 0, -1):
            j = int(self.rnd() * (i + 1))
            a[i], a[j] = a[j], a[i]
        return a

    def normal(self) -> float:
        """A standard normal number (Box-Muller)."""
        return math.sqrt(-2.0 * math.log(self.rnd() + 1e-12)) * math.cos(6.283185307179586 * self.rnd())


def write_bin(path: str, seqs: Sequence[tuple[Any, Sequence[int], int]], vocab: int, ctx: int) -> None:
    """Writes training sequences [(task, tokens, start of the answer), ...] to a compact binary file: four 32-bit
    integers (magic number, sequences, vocabulary, context), then per sequence 16-bit numbers: length, start, tokens."""
    body = array('H')
    for _, a, astart in seqs:
        body.extend([len(a), astart])
        body.extend(a)
    with open(path, 'wb') as f:
        head = array('i', [0x544F524D, len(seqs), vocab, ctx])
        if sys.byteorder == 'big':
            head.byteswap()
            body.byteswap()
        f.write(head.tobytes() + body.tobytes())


def read_bin(path: str) -> tuple[list[tuple[list[int], int]], int, int]:
    """Returns (sequences, vocabulary size, context); a sequence is (tokens, start of the answer)."""
    with open(path, 'rb') as f:
        raw = f.read()
    head, body = array('i', raw[:16]), array('H', raw[16:])
    if sys.byteorder == 'big':
        head.byteswap()
        body.byteswap()
    assert head[0] == 0x544F524D, 'not a TORmer data file: ' + path
    seqs: list[tuple[list[int], int]] = []
    o = 0
    for _ in range(head[1]):
        n, astart = body[o], body[o + 1]
        seqs.append((body[o + 2:o + 2 + n].tolist(), astart))
        o += 2 + n
    return seqs, head[2], head[3]


def check() -> list[str]:
    """Returns a list of problems found in the knowledge base (empty when everything is consistent)."""
    bad: list[str] = []
    ids: set[str] = set()
    names: dict[str, str] = {}
    keys = {r.key for r in KB.refs}
    for e in KB.entities:
        if e.id in ids:
            bad.append('duplicate entity id: ' + e.id)
        ids.add(e.id)
        for field in ('l', 't', 'd'):
            if not getattr(e, field):
                bad.append('entity %s has no %s' % (e.id, field))
        for name in [e.l] + (e.al or []) + (e.qal or []):
            other = names.setdefault(name.lower(), e.id)
            if other != e.id:
                bad.append('the name "%s" points at two entities: %s and %s' % (name, other, e.id))
    for s, rel, o, op in KB.edges:
        for x in (s, o):
            if x not in ids:
                bad.append('relation %s -> %s uses an unknown entity: %s' % (s, o, x))
        if rel not in ('part', 'loc', 'treat', 'cause') and (rel[0] not in '+-0' or (rel[1:] and rel[1:] not in KB.mech)):
            bad.append('relation %s -> %s has an unknown type: %s' % (s, o, rel))
        if not op.get('refs'):
            bad.append('relation %s -> %s has no source' % (s, o))
        bad += ['relation %s -> %s cites an unknown source: %s' % (s, o, k) for k in op.get('refs', []) if k not in keys]
    for c in KB.chunks:
        if not c.refs:
            bad.append('passage %s has no source' % c.id)
        bad += ['passage %s cites an unknown source: %s' % (c.id, k) for k in c.refs if k not in keys]
    return bad


if __name__ == '__main__':
    types: dict[str, int] = {}
    rels: dict[str, int] = {}
    depth: dict[str, int] = {}
    for e in KB.entities:
        types[e.t] = types.get(e.t, 0) + 1
    for _s, rel, _o, _op in KB.edges:
        kind = rel if rel in ('part', 'loc', 'treat', 'cause') else {'+': 'activation', '-': 'inhibition', '0': 'neutral'}[rel[0]]
        rels[kind] = rels.get(kind, 0) + 1
    for r in KB.refs:
        depth[r.read] = depth.get(r.read, 0) + 1
    show = lambda d: ', '.join('%s %d' % kv for kv in sorted(d.items(), key=lambda kv: -kv[1]))
    print('entities   %-4d %s' % (len(KB.entities), show(types)))
    print('relations  %-4d %s' % (len(KB.edges), show(rels)))
    print('passages   %-4d %d words' % (len(KB.chunks), sum(len(c.t.split()) for c in KB.chunks)))
    print('sources    %-4d %s' % (len(KB.refs), show(depth)))
    problems = check()
    for p in problems:
        print('  problem: ' + p)
    print('checks     ' + ('%d problems' % len(problems) if problems else 'no problems found'))
    e = KB.by_id['mTORC1']
    print('\nexample entity:   %s (%s): %s' % (e.l, e.k, e.d))
    s, rel, o, op = next(r for r in KB.edges if r[0] == 'Akt' and r[2] == 'TSC')
    print('example relation: %s %s %s %s' % (s, rel, o, op))
    sys.exit(1 if problems else 0)
