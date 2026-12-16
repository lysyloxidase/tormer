# ADR-004: the model's sentences are checked, and a rule picks a passage's sentence

- **Status:** accepted; decided in steps 10 and 11 of the course, recorded on 16 December 2026
- **Roadmap item:** 0.6

## Context

In a graph answer the transformer writes the sentence from the plan (KAG). A small model drops or invents facts. Seen
in the course: "of Raptor" dropped from AMPK -| mTORC1; a list with repeated names ("Torin1, Torin1, PRAS40,
PRAS40") and DEPTOR missing; an invented list "Inhibitors of mTORC1: the Rag GTPases, RSK and Arf1"; long chains with
the last link written twice. The planner (`realizer.py`) can always write a correct sentence from the plan.

In a text answer the engine has to pick the sentence of the passage that answers the question.

## Decision

1. **The model may only name what the plan names.** While it writes, every entity token and every phosphorylation
   site that is not in the prompt is masked (`Engine.mask_for`).
2. **Its sentence is checked against the plan** (`Engine.verify_kag`). It passes if it equals one of the planner's
   wordings (`match`), or if its signature does (`paraphrase`): the entities and sites in order, a leading yes or no,
   and the sequence of signed verbs. Otherwise it is rejected: the planner's sentence is shown, and the report shows
   the model's.
3. **The planner writes when the model cannot be checked:** when the engine gives both lists or both directions
   (ADR-005), and when the facts do not fit into the context window (status `template`). Without a model, the planner
   always writes.
4. **A passage's sentence is picked by a rule** (`Engine.pick_sentence`): the sentence that shares most word stems with
   the question, plus two for every shared entity, the first one on a tie. The model's own pick, decoded inside a prefix
   tree of the passage's sentences, is shown next to it.

## Consequences

- A sentence that is shown carries the plan's entities, sites and signs in the plan's order. The facts come from the
  graph; the model contributes the wording.
- Measured at step 18 (the user's model): 394 of 409 held-out plans pass the check (393 word for word, 1 reworded),
  and 336 of 366 plans with altered facts. The other sentences are replaced by the planner's.
- Whether the check lets a wrong sentence through has not been measured. Roadmap item 5.2 reads 100 accepted sentences.
- The rule picks the answering sentence of 333 of 345 held-out passages; the model alone picks 173 (step 18). With the
  course's reference model the numbers were 338 of 344 and 181. That is why the rule decides.

## Alternatives

- **Showing the model's sentence unchecked:** rejected, because of the errors above.
- **Always the planner's sentence:** the answers would be as correct, but the transformer would have no part in graph
  answers. Keeping it, checked, shows how far a small model can be trusted with wording.
- **The model picks the passage's sentence:** rejected on the measurement above.
