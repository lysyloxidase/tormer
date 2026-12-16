"""TORmer, roadmap 1.2: the symbolic reader.

It reads a question with the grammar alone: the frames and phrase lists of grammar.py, the same ones from which
datagen.py builds the training questions of the transformer. A question that a frame fits gets that frame's logical
form; a question that no frame fits gets none. Before it matches, the reader undoes what datagen.py adds to a frame: a
prefix ("can you tell me"), a suffix ("in cells"), a third entity at the end ("through mTORC1"), filler words
("actually"), an article before a name, a word after a name ("protein", "activity"), contractions, case and
punctuation. It does not undo the typos and the unrelated words that datagen.py puts into a few questions, so those
count as outside the grammar.

The engine reads with the model, with this reader, or with both (Engine(reader=...), docs/adr/008-symbolic-reader.md).
The reader is there to measure what the transformer adds to its own grammar (hypothesis H1 of ROADMAP.md), and later to
notice when the two readers disagree (roadmap 5.1).

Run:  python evaluation/check_reader.py      the reader and the model, inside and outside the grammar
"""
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from tormer.knowledge.base import KB
from tormer.language import grammar as QG
from tormer.language.text import Lexicon
from tormer.reasoning.rules import flat
from tormer.reasoning.solver import LogicalForm

# What datagen.py may put after a name: a noun after any name ("the TSC2 protein"), and in some frames a word after the
# second name ("mTORC1 activity"); and its one open frame that is an effect question. These are copies: tests/test_reader.py
# checks that they still agree with NOUNS, MODS and OPEN_PASSIVE of datagen.py.
NOUNS = ('protein', 'kinase', 'complex', 'gene', 'pathway')
MODS = ('activity', 'signaling', 'function', 'levels', 'expression', 'rate', 'availability', 'concentration', 'supply')
OPEN_PASSIVE = 'how {is:Y} {Y} {W} by {X}'
SLOT = re.compile(r'\{([^}]+)\}')
MENTION = r'§(?P<%s>\d+)§'
# the kinds of entity that datagen.py puts into a frame's slots (its POOL), by the entity's type
KINDS: dict[str, Callable[[str], bool]] = {
    'any': lambda t: True, 'nonComp': lambda t: t != 'compartment', 'comp': lambda t: t == 'compartment',
    'dis': lambda t: t == 'disease', 'cx': lambda t: t == 'complex', 'prot': lambda t: t in ('protein', 'complex'),
    'actor': lambda t: t not in ('compartment', 'disease')}


def frame_words() -> set[str]:
    """Every word of the question frames and phrase lists: the open slot {W} never takes one (as in datagen.py)."""
    data = [QG.F, QG.PERT, QG.PERT_Y, QG.PERT_0, QG.VERBS, QG.PRE, QG.SUF, QG.FILL, QG.STATE, QG.PASSIVE, QG.PASSIVE_EXTRA]
    return set(re.findall('[a-z]+', json.dumps(data, separators=(',', ':'), ensure_ascii=False).lower()))


def content_words(kb: type[KB], lex: Lexicon) -> set[str]:
    """The words that the open slot {W} takes: words of five letters or more from the passages and the entity
    descriptions that are neither frame words nor names (as in datagen.py)."""
    text = ' '.join([c.t for c in kb.chunks] + [e.d for e in kb.entities])
    fw = frame_words()
    return {w for w in set(re.findall(r'\b[a-z][a-z-]{4,}\b', text, re.A)) if w not in fw and w not in lex.map}


def normal(text: str) -> str:
    """The form in which questions and frames are compared. A name must already be §k§. Lower case without
    punctuation; a hyphen inside a word becomes _ (so that "self-renewal" stays one word); contractions undone; no
    article before a name; no filler words."""
    t = ' '.join(w for w in flat(re.sub(r'(?<=[A-Za-z])-(?=[A-Za-z])', '_', text)).split() if w not in QG.FILL)
    t = re.sub(r'\b(what|where|who|how) s\b', r'\1 is', t)
    t = re.sub(r'\b(does|is|do|are)n t\b', r'\1 not', t)
    return re.sub(r'\b(?:the )+(§\w+§)', r'\1', t)           # "the the X": a frame's article and the name's


def strings(data: Any) -> Iterator[str]:
    """Every string in nested lists and dicts."""
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for v in data.values():
            yield from strings(v)
    elif isinstance(data, (list, tuple)):
        for v in data:
            yield from strings(v)


def alt(words: list[str]) -> str:
    """Any of the words or phrases, longest first."""
    return '(?:%s)' % '|'.join(re.escape(w) for w in sorted({normal(w) for w in words}, key=len, reverse=True))


def forms(sign: int, i: int) -> list[str]:
    """Form i (0 base, 1 third person, 2 past participle, 3 -ing) of every verb of a sign. The third person also
    takes the base form: datagen.py writes "{X} {V}" when X is plural."""
    return [v[i] for v in QG.VERBS[sign]] + ([v[0] for v in QG.VERBS[sign]] if i == 1 else [])


@dataclass(slots=True)
class Frame:
    """A frame of the grammar as a pattern over normal() text (rx); the logical form it stands for (lf: the values 'X'
    and 'Y' are the mentions it captures, 'V' the sign of its verb); the frame as the grammar writes it (text); whether
    datagen.py may put a third entity after it (third); the kinds of entity that its slots X and Y take (kinds)."""
    rx: re.Pattern[str]
    lf: dict[str, Any]
    text: str
    third: bool
    kinds: dict[str, str]


class SymbolicReader:
    """Every frame of the grammar as a pattern, with the logical form that datagen.py gives it."""

    def __init__(self, kb: type[KB] = KB, lex: Lexicon | None = None) -> None:
        self.kb, lex = kb, lex or Lexicon(kb)
        self.content = {w.replace('-', '_') for w in content_words(kb, lex)}   # as normal() writes them
        # names inside the grammar's own words ("at the lysosomal surface", "in tumors"): the engine links them in a
        # question, so a name with these words may also be just the frame's words. So may a word of the grammar that the
        # engine matched to a name only approximately ("regulator": Ragulator)
        texts = [SLOT.sub(' , ', t) for t in strings([QG.F, QG.PERT, QG.PERT_Y, QG.PERT_0, QG.OPEN1, QG.OPEN2, QG.PASSIVE,
                                                       QG.PASSIVE_EXTRA, QG.STATE, QG.THIRD, QG.PRE, QG.SUF, QG.VERBS])]
        self.names: dict[str, set[str]] = {}
        for t in texts:
            for kind, v, p, n in lex.segment(t, True):
                if kind == 'ent':
                    self.names.setdefault(normal(t[p:p + n]), set()).add(v)
        self.words = {w for t in texts for w in normal(t).split()}
        self.frames: list[Frame] = []
        F, E = QG.F, {'intent': 'EFFECT', 'x': 'X', 'y': 'Y'}
        nc, ncY, anyY = {'X': 'nonComp'}, {'Y': 'nonComp'}, {'X': 'nonComp', 'Y': 'any'}
        self.add(F['EFFECT'], E, anyY, third=True, mods=True)
        self.add([p.replace('{P}', '{PART}') for p in QG.PASSIVE], E, anyY, third=True, mods=True)
        yes = {'X': 'actor', 'Y': 'any'}
        self.add(F['YESNO']['v'], {'intent': 'YESNO', 'x': 'X', 'y': 'Y', 'claim': 'V'}, yes, third=True, mods=True, vsign='V')
        for c in (1, -1, 0):
            self.add(F['YESNO'][c], {'intent': 'YESNO', 'x': 'X', 'y': 'Y', 'claim': c}, yes, third=True, mods=True, vsign=c)
        for d in (1, -1):
            with_y, alone = {'intent': 'PERTURB', 'x': 'X', 'dir': d, 'y': 'Y'}, {'intent': 'PERTURB', 'x': 'X', 'dir': d}
            self.add(QG.PERT_Y + QG.PERT[d]['only'], with_y, {'X': 'actor', 'Y': 'nonComp'}, third=True, mods=True, d=d)
            self.add(QG.PERT_0 + QG.PERT[d]['only1'], alone, {'X': 'actor'}, d=d)
        self.add(F['OUT']['v'], {'intent': 'OUT', 'x': 'X', 'filter': 'V'}, nc, vsign='V')
        self.add(F['OUT'][0], {'intent': 'OUT', 'x': 'X', 'filter': 0}, nc)
        for f in (0, 1, -1):
            self.add(F['IN'][f], {'intent': 'IN', 'y': 'Y', 'filter': f}, ncY, mods=True, vsign=f or None)
        self.add(F['IN']['at'], {'intent': 'IN', 'y': 'Y', 'filter': 0}, {'Y': 'comp'})
        drug = F['IN']['drug']
        self.add(drug['v'], {'intent': 'IN', 'y': 'Y', 'filter': 'V', 'type': 'drug'}, ncY, vsign='V')
        self.add(drug[0], {'intent': 'IN', 'y': 'Y', 'filter': 0, 'type': 'drug'}, ncY)
        self.add(drug[-1], {'intent': 'IN', 'y': 'Y', 'filter': -1, 'type': 'drug'}, ncY, vsign=-1)
        prot = {'X': 'prot'}
        self.add(F['PARTS'], {'intent': 'PARTS', 'x': 'X'}, prot)
        self.add(F['PARTOF'], {'intent': 'PARTOF', 'x': 'X'}, prot)
        self.add(F['PARTOF2'], {'intent': 'PARTOF', 'x': 'X'}, {'X': 'prot', 'Y': 'cx'})
        self.add(F['SITE'], {'intent': 'SITE', 'x': 'X', 'y': 'Y'}, {'X': 'prot', 'Y': 'prot'})
        self.add(F['SUBSTR'], {'intent': 'SUBSTR', 'x': 'X'}, prot)
        self.add(F['KINASES'], {'intent': 'KINASES', 'y': 'Y'}, {'Y': 'prot'})
        self.add(F['WHERE'], {'intent': 'WHERE', 'x': 'X'}, nc)
        self.add(F['WHERE2'], {'intent': 'WHERE', 'x': 'X'}, {'X': 'nonComp', 'Y': 'comp'})
        self.add(F['DIS'], {'intent': 'DIS', 'x': 'X'}, {'X': 'dis'})
        self.add(F['DEFINE'], {'intent': 'DEFINE', 'x': 'X'}, {'X': 'any'})
        self.add([fr for fr in F['TEXT2'] + QG.OPEN2 if fr != OPEN_PASSIVE], {'intent': 'TEXT'}, {'X': 'nonComp', 'Y': 'nonComp'})
        self.add(F['TEXT1'] + QG.OPEN1, {'intent': 'TEXT'}, {'X': 'any'})
        self.add(F['TEXT0'], {'intent': 'TEXT'}, {})
        # datagen.py: "how is Y stabilized by X" asks for the effect of X on Y
        self.add([OPEN_PASSIVE], E, {'X': 'nonComp', 'Y': 'nonComp'})
        for i, group in enumerate(QG.OODF):
            k = 'abcdef'[i]
            self.add([fr.replace('{%s}' % k, '{OOD%s}' % k) for fr in group], {'intent': 'OOD'}, {})
        self.add(QG.OOD0, {'intent': 'OOD'}, {})
        # a perturbation phrase ("loss of {X}") becomes one word and the name: "npdown §k§"; the states' own phrases
        # ("cells are under {X}") hold only for a state
        self.perts: list[tuple[re.Pattern[str], str, bool]] = []
        for d, way in ((1, 'up'), (-1, 'down')):
            for slot in ('np', 'cl'):
                self.perts += [(self.phrase(ph), slot + way, False) for ph in QG.PERT[d][slot]]
        for slot in ('np', 'cl'):
            self.perts += [(self.phrase(ph), slot + 'up', True) for ph in QG.STATE[slot]]
        affix = lambda ws: sorted({normal(w) for w in ws if normal(w)}, key=len, reverse=True)
        self.pre, self.suf = affix(QG.PRE), affix(QG.SUF)
        # a third entity as datagen.py appends it (" through {Z}", " in a {Z}-dependent manner"), at the end
        self.third = re.compile(' (?:%s)$' % '|'.join(self.pattern(t, None).replace(MENTION % 'Z', r'§\d+§') for t in QG.THIRD))

    def add(self, frames: list[str], lf: dict[str, Any], kinds: dict[str, str], third: bool = False, mods: bool = False,
            vsign: int | str | None = None, d: int = 0) -> None:
        """Adds frames with their logical form and the kinds of entity of their slots. third: datagen.py may put a third
        entity after them; mods: a word such as "activity" may follow {Y}; vsign: the sign of their plain verb ({V},
        {Vs}, {Ved}, {Ving}): 1, -1 or 0, None for either of 1 and -1 (datagen.py picks one at random), 'V' to read it
        off the question; d: the direction of the perturbation that {NP} and {CL} stand for (0: either, when the logical
        form has none)."""
        for fr in dict.fromkeys(frames):
            for way in [d] if d or not ('{NP}' in fr or '{CL}' in fr) else [1, -1]:
                self.frames.append(Frame(re.compile(self.pattern(fr, vsign, way, mods)), lf, fr, third, kinds))

    def pattern(self, frame: str, vsign: int | str | None, d: int = 0, mods: bool = False) -> str:
        """The regular expression of a frame: each slot becomes the words it can take."""
        slots: dict[str, str] = {}

        def mark(m: re.Match[str]) -> str:
            name = m.group(1)
            if name in ('X', 'Y', 'Z'):
                return ' §%s§ ' % name.lower()        # a name: normal() then drops an article before it
            key = 'zq%sq' % 'abcdefghijklmnopqrstuvwxy'[len(slots)]
            slots[key] = self.slot(name, vsign, d)
            return ' %s ' % key
        rx = re.escape(normal(SLOT.sub(mark, frame)))
        after = {'x': NOUNS, 'y': NOUNS + MODS if mods else NOUNS, 'z': ()}
        for name in ('x', 'y', 'z'):
            rx = rx.replace('§%s§' % name, MENTION % name.upper() + ('(?: (?:%s))?' % '|'.join(after[name]) if after[name] else ''))
        for key, r in slots.items():
            rx = rx.replace(key, r)
        return rx

    def slot(self, name: str, vsign: int | str | None, d: int) -> str:
        if name in ('does:X', 'does:Y'):
            return '(?:does|do)'
        if name in ('is:X', 'is:Y'):
            return '(?:is|are)'
        if name in ('has:X', 'has:Y'):
            return '(?:has|have)'
        if name in ('W', 'W2'):
            return r'(?P<%s>[a-z_]+)' % name           # a content word: checked in readings()
        if name in ('NP', 'CL'):
            return '%s%s %s' % (name.lower(), 'up' if d > 0 else 'down', MENTION % 'X')
        if name == 'PART':
            return alt([v[2] for s in (0, 1, -1) for v in QG.VERBS[s]] + QG.PASSIVE_EXTRA)
        if name.startswith('OOD'):
            return alt(QG.OODW[name[3:]])
        m = re.fullmatch(r'V(0|\+|-)?(s|ed|ing)?', name)
        if not m:
            raise ValueError('unknown slot {%s}' % name)
        i = {None: 0, 's': 1, 'ed': 2, 'ing': 3}[m.group(2)]
        if m.group(1):
            return alt(forms({'0': 0, '+': 1, '-': -1}[m.group(1)], i))
        if vsign == 'V':
            return '(?:(?P<vpos>%s)|(?P<vneg>%s))' % (alt(forms(1, i)), alt(forms(-1, i)))
        return alt(forms(1, i) + forms(-1, i)) if vsign is None else alt(forms(int(vsign), i))

    def phrase(self, ph: str) -> re.Pattern[str]:
        """A perturbation phrase as a pattern that can stand anywhere in a question."""
        return re.compile(r'(?<![\w§])%s(?![\w§])' % self.pattern(ph, None))

    def undressed(self, text: str) -> list[tuple[str, bool]]:
        """The question without what datagen.py adds around a frame, in every way that can be undone: (text, whether a
        third entity was taken off its end). datagen.py appends a third entity only to a frame that ends in a name; a
        word may then follow the name ("mTORC1 activity through Rheb")."""
        texts = {text}
        texts |= {t[len(p) + 1:] for t in list(texts) for p in self.pre if t.startswith(p + ' ')}
        texts |= {t[:-len(s) - 1] for t in list(texts) for s in self.suf if t.endswith(' ' + s)}
        out = {(t, False) for t in texts}
        for t in texts:
            m = self.third.search(t)
            if m and re.search(r'§\d+§(?: (?:%s))?$' % '|'.join(NOUNS + MODS), t[:m.start()]):
                out.add((t[:m.start()], True))
        return sorted(out)                               # sorted: the readings come in the same order on every run

    def reduced(self, text: str, ids: list[str]) -> list[str]:
        """The text, and the text with one perturbation phrase made into its word and name ("npdown §k§")."""
        out = {text}
        for rx, word, states_only in self.perts:
            for m in rx.finditer(text):
                k = int(m.group('X'))
                if not states_only or self.kb.by_id[ids[k]].t == 'state':
                    out.add('%s%s §%d§%s' % (text[:m.start()], word, k, text[m.end():]))
        return sorted(out)

    def readings(self, text: str, ids: list[str]) -> Iterator[tuple[LogicalForm, Frame]]:
        """Every logical form that a frame gives to a normal() question whose names are §k§ (k: the place in ids)."""
        for t, cut in self.undressed(text):
            for s in self.reduced(t, ids):
                for fr in self.frames:
                    m = fr.rx.fullmatch(s) if fr.third or not cut else None
                    if not m or any(w in m.groupdict() and m.group(w) not in self.content for w in ('W', 'W2')) or \
                            any(not KINDS[fr.kinds.get(g, 'any')](self.kb.by_id[ids[int(m.group(g))]].t)
                                for g in ('X', 'Y') if g in m.groupdict()):
                        continue
                    lf = LogicalForm()
                    for k, v in fr.lf.items():
                        lf[k] = ids[int(m.group(v))] if v in ('X', 'Y') else (1 if m.group('vpos') else -1) if v == 'V' else v
                    yield lf, fr

    def read(self, question: str, mentions: list[tuple[int, int, str, bool]]) -> list[tuple[LogicalForm, list[str]]]:
        """The distinct logical forms of a question, each with the frames that give it. mentions: (position, length,
        entity, whether it was matched approximately) of each name in the question, as the engine links them."""
        question = question.replace('§', ' ')             # the reader's own mark for a name (same length: same positions)
        ids = [i for _, _, i, _ in mentions]
        # a name made of the grammar's own words ("in tumors") is read as a name, and as those words
        surface = [normal(question[pos:pos + n]) for pos, n, _, _ in mentions]
        own = [k for k, (_, _, i, fuzzy) in enumerate(mentions) if i in self.names.get(surface[k], ())
               or fuzzy and all(w in self.words for w in surface[k].split())]
        out: dict[str, tuple[LogicalForm, list[str]]] = {}
        for keep in [c for r in range(min(len(own), 3) + 1) for c in combinations(own, r)]:
            text = question
            for k, (pos, n, _, _) in sorted(enumerate(mentions), key=lambda t: -t[1][0]):
                if k not in keep:
                    text = text[:pos] + ' §%d§ ' % k + text[pos + n:]
            for lf, fr in self.readings(normal(text), ids):
                key = json.dumps(lf, sort_keys=True)
                if fr.text not in out.setdefault(key, (lf, []))[1]:
                    out[key][1].append(fr.text)
        return list(out.values())


def unmarked(q: str) -> tuple[str, list[tuple[int, int, str, bool]]]:
    """A generated question as a user would type it, with its mentions: ⟦E:id⟧ becomes the word NAME."""
    text, mentions = '', []
    for part in re.split(r'(⟦E:[^⟧]+⟧)', q.replace('⟦<cap>⟧', '')):
        if part.startswith('⟦E:'):
            mentions.append((len(text), 4, part[3:-1], False))
            text += 'NAME'
        else:
            text += part
    return text, mentions
