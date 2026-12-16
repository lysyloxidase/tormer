"""Rules that the engine applies on top of the model while it reads a question; each one leaves a note in the answer.

  WHY               a question that asks for a reason ("why", "how come") is answered from the text (step 17)
  BY_WHAT           "By what is Y activated?" asks for regulators, the kinases of something, or the text (step 18)
  wording_patterns  the grammar's perturbation phrases, each with its direction ("loss of {X}": down) (step 18)

Why they exist, what they were measured to do and where they fail: docs/adr/005-reading-rules.md.
"""
import re

from tormer.language import grammar as QG

WHY = re.compile(r'\b(why|how come)\b', re.I)              # questions that ask for a reason (step 17)
# Step 18: "By what is Y activated?" asks for a list of regulators (or for the text), after the grammar's own openers.
BY_WHAT = re.compile(r'^(?:%s)?by (?:what|which|whom)\b' % '|'.join(
    re.escape(p.strip(' ,:').lower()) + r'\W+' for p in QG.PRE if p.strip()))


def flat(text: str) -> str:
    """Lower case, every character that is not a letter, a digit or § becomes a space (for matching phrases)."""
    return ' '.join(re.sub(r'[^\w§]+', ' ', text.lower()).split())


def wording_patterns() -> list[tuple[re.Pattern[str], int, bool, str]]:
    """Step 18: the perturbation phrases of the grammar, each with the direction it means ("loss of {X}": down,
    "{X} treatment": up). In a question every mention becomes §k§ (k = its place among the mentions); {X} matches one."""
    out: list[tuple[re.Pattern[str], int, bool, str]] = []

    def add(phrase: str, d: int, states_only: bool = False) -> None:
        p = phrase.lower()
        if p.strip() == '{x}' or re.search(r'\{(?!x\}|y\}|is:x\}|is:y\}|does:x\}|does:y\})[^}]*\}', p):
            return                                     # a bare {X}, or a slot that is not an entity ({NP} ...)
        for k, v in (('{x}', ' XSLOT '), ('{y}', ' YSLOT '), ('{is:x}', ' ISX '), ('{is:y}', ' ISX '),
                     ('{does:x}', ' DOESX '), ('{does:y}', ' DOESX ')):
            p = p.replace(k, v)
        rx = re.escape(flat(p))
        for k, v in (('xslot', r'§(?P<x>\d+)§'), ('yslot', r'§\d+§(?: [a-z]+){0,2}'), ('isx', '(?:is|are)'), ('doesx', '(?:does|do)')):
            rx = rx.replace(k, v)
        out.append((re.compile(r'(?<![\w§])' + rx + r'(?![\w§])'), d, states_only, phrase))

    for d in (1, -1):
        for key in ('np', 'cl', 'only', 'only1'):
            for ph in QG.PERT[d][key]:
                add(ph, d)
    for key in ('np', 'cl'):
        for ph in QG.STATE[key]:
            add(ph, 1, True)                           # "cells are under hypoxia": the state is there, so up
    return out
