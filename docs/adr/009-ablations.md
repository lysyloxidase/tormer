# ADR-009: switches for the ablations, and what each part contributes

- **Status:** accepted; decided in roadmap item 1.3 on 16 December 2026
- **Roadmap item:** 1.3

## Context

The engine grew part by part over 18 steps, and each part was judged on the hand-written questions of `natural*.py`,
written by the same author as the grammar. Since item 1.1 there is a benchmark written from outside the project. Which
parts carry the answers, and which only help on the questions they were tuned on?

## Decision

1. **Three new switches**, all on by default, so that no answer changes:
   - `check`: when it is off, the model's sentence for a graph answer is shown even when the plan check rejects it,
     with a note (the check itself: ADR-004);
   - `graph`: when it is off, a question read as a graph question is answered from the text passages, with a note;
   - `text`: when it is off, a question that would be answered from a passage gets no answer (mode `NONE`). Entity
     cards (`DEFINE`) stay, because they are the graph's own descriptions, and so does the out-of-scope answer.
2. **The other parts already had switches**: `why_text` (step 17), `wording` and `by_what` (step 18), `learned`
   (the trained search, ADR-006) and `reader` (ADR-008). An engine without a model stands for "no transformer": its
   readings are an entity card or the text, its graph sentences are the planner's, and a passage's sentence is picked
   by word overlap.
3. **One script measures them all**: `python evaluation/ablate.py`. It answers every hand-written question (304, all
   development material) and every benchmark question (160) once for each row.

## Measured (16 December 2026, one model)

Hand-written questions: read = the reading is right, route = the answer took the right route (both as `evaluate.py`
counts them). Benchmark: right answers to graph and text questions, abstentions on questions outside the knowledge
base, and claims supported by the knowledge base; test counts only.

| row | read | route | dev graph | dev text | dev outside | dev claims | test graph | test text | test outside | test claims |
|---|---|---|---|---|---|---|---|---|---|---|
| everything on (the step-18 engine) | 277 | 284 | 23/33 | 1/13 | 0/8 | 46/49 | 41/66 | 5/24 | 0/16 | 102/112 |
| without the rule of step 17 | 277 | 276 | 23/33 | 1/13 | 0/8 | 46/49 | 41/66 | 5/24 | 0/16 | 102/113 |
| without the rules of step 18 | 264 | 272 | 23/33 | 1/13 | 0/8 | 46/49 | 41/66 | 5/24 | 0/16 | 103/112 |
| without the rules of steps 17 and 18 | 264 | 264 | 23/33 | 1/13 | 0/8 | 46/49 | 41/66 | 5/24 | 0/16 | 103/113 |
| without the trained search | 277 | 283 | 23/33 | 1/13 | 0/8 | 48/51 | 40/66 | 5/24 | 0/16 | 98/108 |
| without the plan check | 277 | 284 | 22/33 | 1/13 | 0/8 | 45/47 | 40/66 | 5/24 | 0/16 | 103/113 |
| without the graph (text answers only) | 277 | 74 | 13/33 | 1/13 | 0/8 | 33/33 | 14/66 | 2/24 | 0/16 | 70/70 |
| without the text (graph answers only) | 277 | 230 | 16/33 | 0/13 | 3/8 | 34/37 | 34/66 | 4/24 | 11/16 | 73/83 |
| the grammar reads instead of the model | 239 | 242 | 17/33 | 1/13 | 0/8 | 36/37 | 31/66 | 4/24 | 0/16 | 86/89 |
| without the transformer | 10 | 56 | 9/33 | 4/13 | 0/8 | 37/37 | 10/66 | 4/24 | 0/16 | 74/74 |

## Consequences

- **The graph carries the system.** Without it, 212 of the 284 right routes are lost, and right graph answers on the
  benchmark fall from 23 to 13 (development) and from 41 to 14 (test).
- **The text answers, and it is also why TORmer never abstains.** Without the passages, 54 routes are lost, and 7
  development graph questions lose their right answer: they had been answered from a passage, because their plan was
  empty or their reading was the text (two of them, b047 and b080, the hand reading of item 1.1 had already found not
  to answer the question). But the questions outside the knowledge base are then abstained on: 3 of 8 (development)
  and 11 of 16 (test), against none with the text. Most answers to questions outside the knowledge come from the
  fallback to the nearest passage; item 5.1 has to start there.
- **The rules of steps 17 and 18 were tuned on hand-written questions, and they do not carry over.** Turning both off
  loses 22 right routes there and gains 2, but changes no development answer of the benchmark and no test count.
- **The trained search and the plan check change about one benchmark answer each.** The check: development b003,
  which the hand reading of item 1.1 had already found not to answer the question, and one test graph question. The
  search: one test graph question. Neither changes the supported share of claims much.
- **The transformer's reading** is worth 42 routes over the grammar alone (45 lost, 3 gained), and 6 (development)
  and 10 (test) right graph answers; together with item 1.2 this supports hypothesis H1.
- **Without the transformer, 3 more development text questions are right** (4 of 13 against 1). Every question that
  names an entity then gets that entity's whole card, several sentences that often hold the key fact. The full engine
  answers with one sentence of the best passage, or with a card shown without the entity's name (found in item 1.1),
  and that sentence often misses the fact. Both are candidates for the engine fixes of item 1.5.
- **Open:** the parts that depend on the model (both rule sets, the check, the reading) need the range across seeds
  from item 2.2 before a difference of one or two answers means anything.
