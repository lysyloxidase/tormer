# ADR-005: rules on top of the model's reading

- **Status:** accepted; fixes A and C after step 12, the why rule in step 17, the wording and "by what" rules in
  step 18; recorded on 16 December 2026
- **Roadmap item:** 0.6

## Context

The course measured weak spots of the reading model (ADR-003). Changes to the data fixed some of them later (fix B),
but not all:

- **The sign of a list question** was close to a coin flip on the course's reference model: of the "What
  activates/inhibits Y?" questions for 26 entities, 35 right, 10 backwards and 7 without a sign. The generator had
  picked verbs at random, so "what activates" never occurred among its 37,921 reading questions. The direction of a
  perturbation had the same weakness: one model read "What happens if mTORC1 is inhibited?" as raising mTORC1 (58%).
- **Questions that ask why** were often read as graph questions: all 33 hand-written ones should go to the text, and
  four families of them were read right or wrong depending on the training run.
- **Rare perturbation phrases** were a lottery between runs: "Y when cells are given <drug>" was read in the right
  direction 8, 39, 23 and 24 times out of 40 by four models; "What goes wrong when X is missing?" 0, 13, 40 and 11.
- **"By what is Y activated?"** was read backwards (what Y activates) by 3 of 4 models. Adding such questions to the
  data moved the errors elsewhere (ADR-007).

## Decision

Each rule is a switch of `Engine`, and each one leaves a note in the answer when it changes something.

1. **Both lists (fix A, `sign_sure` = 0.7).** When the model's probability for the sign of a list question (`IN`,
   `OUT`) is below 0.7, both lists are given, each as long as it is on its own.
2. **Both directions (fix C, the same threshold).** When the probability of the direction of a perturbation is below
   0.7, raising and lowering are both described.
3. **Why (step 17, `why_text`).** A question with "why" or "how come" that the model read as a graph question is
   answered from the text.
4. **Wording (step 18, `wording`).** The grammar's perturbation phrases, 226 with a known direction ("loss of {X}":
   down, "{X} treatment": up), are matched next to the perturbed entity. When they point to one direction, the reading
   is restricted to it and is not broadened.
5. **By what (step 18, `by_what`).** A question that starts with "by what", "by which" or "by whom" (after the
   grammar's openers) may only be read as the regulators of something, its kinases, or a text question. The intent's
   probability is then counted among these three; otherwise `min_conf` would send nearly all of them to the text
   (the model gave the right intent 1% to 4%).

## Consequences

- **Fix A** caught 9 of 10 backwards readings on the reference model, but also broadened 24 of 35 right ones. It cannot
  catch a backwards reading the model is sure of; a data fix after it (fix B, plain verbs more often) removed those.
  On the user's model at step 18, `check_signs.py` finds no backwards sign and no guess (`reference/step18`).
- **Why:** on a twin model routes stayed 79 and 72 in `natural.py` and `natural2.py` and rose from 52 to 54 in
  `natural4.py`; every question of the why families was answered from the text. Text questions without "why" are
  still often read as graph questions (*Known limitations* in README.md).
- **Wording and by what:** on four models the right routes on development material rose and none was lost (for
  example 78 to 79, 73 to 74, 56 to 57 and 41 to 45 in natural, natural2, natural4 and natural5 on one twin). On the
  user's model they rose from 248 to 258. On `natural6.py`, written after the rules were frozen, reading and routes went
  from 24 and 24 to 28 and 26.
- **Rules are phrases, and they fail outside the phrases.** `natural6.py` found: "in cells treated with Torin1" read
  as lowering Torin1 (98%); "after rapamycin treatment is stopped" read as raising it, because "{X} treatment" means
  up; three "by what" questions sent to the text. Roadmap item 1.5 takes these on.
- Each rule can be switched off: `evaluate.py --before-step18` reproduces the engine without the step-18 rules
  exactly, and `tests/test_rules.py` runs each rule on and off.

## Alternatives

- **More training data for each construction:** tried for passives and "by what" (ADR-007). For the direction phrases
  the step-18 diagnosis judged it unlikely to help: the passive had needed about ten times more examples (660 instead
  of about 60) before its reading became stable.
- **Raising `min_conf` instead:** measured in step 17 without gain (ADR-003).
- **A symbolic reader for all questions:** roadmap item 1.2.
