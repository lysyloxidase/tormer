# ADR-003: reading a question inside a grammar

- **Status:** accepted; decided in step 10 of the course, recorded on 16 December 2026
- **Roadmap item:** 0.6

## Context

A graph answer starts from a logical form such as `effect(insulin on mTORC1)`. The solver executes it on the graph, so
a logical form must be well formed and may only name entities that the question names. The transformer that reads the
question has 225 thousand parameters and learnt from generated questions. Left to write freely, it could produce a
form that the solver cannot execute, or name an entity the question never mentioned.

## Decision

1. **Linking comes first.** The question's entities are found by their names and synonyms (`kb.py`). A word that is
   not in the corpus can still be an entity: a name with an ending ("insulins"), or, for words of seven letters or more,
   a name one edit away with the same first letter ("rapamycine"). A tie between two entities counts as no match
   (`Engine.link`, `Engine.fuzzy`).
2. **The model reads inside the grammar.** At every step only the tokens that the grammar allows can be chosen: an
   intent first, then its arguments (`Engine.parse`). An intent is allowed only if the question names enough entities
   for it (two for `EFFECT`, one for `PERTURB`, a disease for `DIS`, none for `OOD`). An entity argument must be one
   of the question's entities.
3. **The probabilities are kept.** For every chosen token the engine keeps the probability that the unconstrained model
   gave it: the intent's (`p_intent`), the lowest of all (`conf`), and those of the sign or the direction (`signs`).
4. **An unsure reading goes to the text.** If `p_intent` is below `min_conf` = 0.5, the question is answered from the
   text passages, with a note.
5. **What happens with a reading.** A graph intent goes to the solver. If the plan is empty, the text passages are
   searched instead, with a note. `TEXT` goes to the search. A question that names no entity is out of scope if the
   model read it as `OOD`, or if the best passage is far from it (vector similarity below 0.25). Without a model, a
   question that names an entity is answered with its entity card, and any other one from the text passages.

## Consequences

- The solver never receives a malformed form, nor one about an entity that the question does not name. Misreadings
  remain, but only among well-formed readings, and a confident one passes every threshold: the model read "What role
  does Rheb play in mTORC1 activation?" as `perturb(Rheb up, read out mTORC1)` at 99% (`natural.py` #10).
- Measured at step 18 (`reference/step18/evaluate.txt`, the user's model): 676 of 700 held-out generated questions
  read into the exact form; hand-written questions read right 40 of 40, 38 of 40, 77 of 80, 54 of 60 and 40 of 50 in
  `natural.py` (two halves), `natural2.py`, `natural4.py` and `natural5.py`. All of these are development material.
- In step 17, thresholds from 0.5 to 0.9 were compared on 240 questions of that step's diagnosis: 204 to 218 of them
  came out right, the most at 0.5 to 0.6. A higher `min_conf` did not help, so it stayed at 0.5.
- The rules of ADR-005 work inside this frame: they narrow the choices or move a question to the text. None of them
  writes a logical form by hand.
- The out-of-scope threshold of 0.25 was set when the engine was written and has not been measured on its own.
  Roadmap item 5.1 measures abstention.

## Alternatives

- **Free decoding with a check afterwards:** not used. A malformed or invented form would need a fallback anyway, and
  the grammar makes it impossible from the start.
- **A symbolic parser instead of the model:** not built yet. Roadmap item 1.2 builds one and measures what the
  transformer adds to it.
