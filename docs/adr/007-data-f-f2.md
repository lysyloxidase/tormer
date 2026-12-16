# ADR-007: data versions F and F2 were not adopted

- **Status:** accepted; decided in step 17 of the course, recorded on 16 December 2026
- **Roadmap item:** 0.6

## Context

In step 17 two kinds of questions were read badly:

- passive phrases that the grammar's verb lists lack: "X is removed" was read right 0 of 40 times on all four models
  tried, "kept in check" on some models only;
- "By what is Y activated?", read backwards (as what Y activates) on 3 of the 4 models.

Step 15 had shown that adding a missing construction to the generated data can work: 660 passive questions (data E2)
made the reading of the passive stable.

## What was tried

Each version was trained twice (seeds 1 and 3) and judged on development material only. `natural5.py` had been
written and frozen before F2, and its counts were not looked at before the decision.

- **F** = E2 plus 280 effect questions with 14 extra passive phrases ("removed", "cleared", "kept in check", "ramped
  up", ...) and 300 list questions of the form "By what (which proteins, which molecules, whom) is Y activated?", with
  other verbs too. The targets were met on both seeds: "removed" 40 of 40, and the three "by what" families went from
  none to all or nearly all. But "What is activated by X?", which E2 read right 33 of 33 times, was now read as the
  activators of X 5 times on seed 1, and "How does X activate Y?" went to the text 13 times of 40 on seed 3 (E2: 4).
  F was adopted at first, together with the why rule (ADR-005).
- **F2** = F plus 300 questions of the mirror form "What is activated by X?", meant to repair that. Validation loss got
  worse on both seeds (0.1653 and 0.1603, against 0.1424 and 0.1382 for F). "What is activated by X?" was right 33 of
  33 times on seed 1 and 9 of 33 on seed 3. Passive questions fell to 492 and 518 of 560.

## Decision

F2 was rejected, and F with it. Every added "is Ved by" construction moved the errors of word order to other
questions instead of removing them. The data became **G** = E2 plus the 280 questions with the extra passive phrases
only. G kept the gains on the passive ("removed" 39 and 40 of 40) and every control ("What is activated by X?" 33 of
33, "How does X activate Y?" 40 of 40, on both seeds). "By what" questions stayed a known limitation until step 18
handled them in the engine, with no new data (ADR-005).

## Consequences

- The current model is trained on data G (README.md). `datagen.py` has no "by what" questions.
- A change to the data acts on the whole sample, not only on its target. It has to be judged on controls and on more
  than one seed. Roadmap rule 4 now asks for at least five seeds; this decision used two.
