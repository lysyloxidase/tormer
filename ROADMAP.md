# TORmer roadmap

This plan starts from the state after step 18 (see README.md) and works towards four things at once:
- a model built from scratch;
- current ML and LLM engineering practice;
- knowledge-graph engineering;
- a neurosymbolic system that people can trust.

The items are in the order of work. Each one says, before any work starts, why it is there, what it should show, how
that is measured and when it counts as done.

## Rules for every item

1. **Write the hypothesis, the measure and the acceptance rule before the work.** An item without a research question,
   such as tooling or a refactor, has a single rule: the outputs stay the same.
2. **Same outputs after every refactor.** The reference is `reference/step18/` (item 0.2). A change that should not
   alter behaviour must reproduce it exactly (`python tools/make_reference.py --compare step18 <new>`).
3. **Test discipline.** Decide on development material only. Write a fresh test after a change is frozen, report
   counts only, and reveal once. A revealed test becomes development material.
4. **Model changes need several runs.** Two runs of the same recipe differed by 32 of 40 questions in one family. Judge
   any change to the model or the data on at least 5 seeds, and report the median and the range. Accept only an effect
   larger than the baseline's range.
5. **Dependencies (ADR-001).** The part that answers questions stays pure Python with the standard
   library. Outside code is allowed only for four things: development tools (ruff, mypy, pytest, CI), a second training
   backend, comparisons with other systems, and data imported offline as versioned snapshots.
6. **Privacy.** Nothing stores the text of users' questions by default.

Sizes are rough. S is an evening, M a few sessions, L a week or more.

## Phase 0: foundations (no change in behaviour)

### 0.1 Dependency policy (S)
- **Why:** the project began as "everything by hand", and most items below bring outside code.
- **Do:** confirm or change rule 5, and write it as `docs/adr/001-dependencies.md`.
- **Done when:** every later item says which side of that line it is on.
- **Status:** done on 16 December 2026: rule 5 accepted as proposed (`docs/adr/001-dependencies.md`).

### 0.2 Version control and the reference (S)
- **Do:** run `python tools/make_reference.py step18`. It writes `reference/step18/`: the outputs of evaluate.py and
  the five checks, `eval.json`, and a manifest with the checksums of the code and the model. Then create a Git
  repository (`.gitignore` and `.gitattributes` are provided), make the first commit and tag it `step-18`. The
  repository keeps `out/model.json`, `out/retriever.json` and `out/tokenizer.json`. `python -m tormer datagen`
  rebuilds the rest of `out/` exactly.
- **Done when:** a fresh clone, followed by `python -m pip install -e .`, `python -m tormer datagen` and
  `python tools/make_reference.py check`, compares equal to `step18`.
- **Status:** done on 16 December 2026 (commit 4c6ebb1, tag `step-18`). The generated files and the old backup folders
  (`out_C/`, `out_E2/`) left the repository but stay in the history of the first commit.

### 0.3 Package layout (M)
- **Do:** move the code into `src/tormer/` and add a `pyproject.toml`. The package has no dependencies and one
  command, `python -m tormer` (or `tormer`), with the subcommands ask, app, datagen, train and retriever. The
  measurements run as scripts: `python evaluation/evaluate.py`. The old commands (`python engine.py` and so on) are
  gone; README.md lists the new ones.

  ```
  src/tormer/
    knowledge/   kb.py (data), base.py (loading and checks)
    graph/       graph.py
    reasoning/   solver.py
    language/    text.py, grammar.py, realizer.py
    retrieval/   vectordb.py, retriever.py
    model/       model.py
    training/    datagen.py, train.py
    engine.py    the pipeline
    api/         app.py
    paths.py     where out/ is;  __main__.py  the commands
  evaluation/    evaluate.py, check_*.py, natural*.py, bench/ (questions are data, not package code)
  ```
- **Done when:** rule 2 holds.
- **Status:** done on 16 December 2026. Besides the six measurements, the data that `datagen` writes, the weights of
  the trained search and a short training run came out identical, also with Windows' way of starting processes.

### 0.4 Types and linting (M), in three parts
- **0.4a, tools.** Add ruff (linting only; the hand-aligned style stays, so no automatic formatting) and mypy, in
  lenient mode, as development tools: `python -m pip install -e ".[dev]"`. Fix what they find. Move the engine's
  rules (why, wording, by what) into `reasoning/rules.py`.
  **Status:** done on 16 December 2026. Ruff passes with the rules E, W, F, I and B; mypy passes on 39 files; rule 2
  holds, and so do the data that datagen writes and a short training run.
- **0.4b, type hints.** Add type hints to every function, module by module, and make mypy strict for each module
  that is done (`disallow_untyped_defs` in `[[tool.mypy.overrides]]` of pyproject.toml).
  **Status:** part 1 done on 16 December 2026: knowledge, graph, reasoning, language/text and the commands. Part 2
  done the same day: language/realizer, retrieval and model; the search, retrained with the typed code on another
  system, came out with the same weights as the one in the repository. Part 3 done the same day: training, engine
  and api. mypy is now strict for the whole package; the data generator and the training script, which reuse short
  names section by section, also get mypy's `allow_redefinition_new`.
- **0.4c, record classes** (`docs/adr/002-records.md`). Records with a fixed shape become slotted dataclasses.
  Logical forms, plans and answers stay dicts, because they are written to JSON and copied with changes, and get typed
  subclasses of `Obj` instead. Pydantic is not used: the dataclasses and the checks in `base.py` already validate the
  data, and rule 5 keeps the core free of libraries.
  **Status:** done on 16 December 2026, in three parts: `Entity`, `Chunk`, `Ref` and `Edge`; then the graph's search
  states, routes and effects, the mentions in a question, the search records and hits, and the data generator's
  sentences; then the parser's reading, the check of a sentence and the parts of a plan (`NetEffect`, `Outcome`) as
  dataclasses, and `LogicalForm`, `Plan` (a subclass of `LogicalForm`) and `Answer` as typed subclasses of `Obj`.
  mypy no longer sees `Obj`'s attribute access, so a field that a class does not declare is now a mypy error.
- **Done when:** ruff and mypy pass in their strict settings for every module, and rule 2 holds.
- **Status of 0.4:** done on 16 December 2026.
- **Note:** the tools are installed into the same Python as the project. A separate environment (`.venv`) comes with
  PyTorch in item 2.1, where keeping a large library apart matters.

### 0.5 Tests and CI (M)
- **Do:** write tests with pytest, a development tool.
  - Unit tests: signs along graph routes, solver plans for fixed logical forms, a tokenizer round trip, HNSW against
    exact search, the model's forward pass against stored scores, a gradient check on a tiny model, and the rules of
    steps 17 and 18 on fixed questions.
  - Regression tests: the answers to a fixed list of 50 questions, and the numbers in `reference/step18`.
  - CI on GitHub Actions: linting, types, unit tests and the fast regression tests. There is no training in CI,
    because the model is in the repository.
- **Done when:** CI is green in under 10 minutes, and a sign deliberately flipped in kb.py makes a test fail.
- **Status:** written on 16 December 2026: 121 tests that take about 15 seconds, with their stored results in
  `tests/data/` (written by `tests/make_data.py`). Flipping the sign of any one of the 127 signed edges of kb.py makes
  the test of the sign table fail; each of the 127 was tried. Flipping TSC -| Rheb makes 9 tests fail. The CI file
  `.github/workflows/ci.yml` runs ruff, mypy and pytest on Python 3.12 and 3.13, and the measurements of
  `reference/step18`. Run from scratch on another computer, the two jobs took about half a minute and three minutes.
  The first run on GitHub, for commit 080dd0e, was green; every job there has a limit of 10 minutes.

### 0.6 Licence and decision records (S)
- **Do:** choose a licence for the code (for example MIT or Apache-2.0). Add a note on the knowledge base: its
  passages were written for this project, and its references are citations. Write `docs/adr/` records for the
  decisions already taken:
  - reading constrained by the grammar;
  - the plan check with the planner's fallback sentence;
  - the why rule, the wording rule and the by-what rule;
  - the card penalty and the trained search;
  - data versions F and F2, and why they were rejected.
- **Done when:** every rule in the engine points to its record.
- **Status:** done on 16 December 2026. The licence is MIT (`LICENSE`, and `license` in pyproject.toml); README.md has
  a section on it with the note on the knowledge base. The records are ADR-003 (reading), ADR-004 (the checked
  sentences), ADR-005 (the rules on top of the reading, fixes A and C included), ADR-006 (search) and ADR-007 (data F
  and F2). The docstring of `Engine` lists every threshold and switch with its record, the rules point to their records
  where they act, and `tests/test_records.py` fails if a switch has no record or a record named in the code is missing.

## Phase 1: measure before building

### 1.1 Independent benchmark (L)
- **Why:** natural.py to natural6.py were written by the same author as the grammar. They measure how a question is
  read, not whether the answer is true.
- **Do:** build `bench/` with 150 to 200 questions from outside the project. They can come from people who have not
  seen the grammar (a biologist, students), or be written in our own words from textbooks, courses or review papers.
  - Each question gets a gold answer (key facts, each with a reference), the kind of answer (graph, text, or outside
    the knowledge) and a difficulty.
  - Split: one third for development, two thirds for the test, frozen and reported as counts only.
  - A scorer for three things. Correctness: the key facts are present and no false fact is added. Faithfulness: every
    fact in the answer is supported by its cited source. Abstention: questions outside the knowledge get "not in the
    knowledge base".
- **Hypothesis:** none. This is the instrument for everything after it.
- **Done when:** a second person has checked the gold answers on a sample, and the agreement is reported.
- **Status:** started on 16 December 2026. `bench/` holds 160 questions written from two reviews (Saxton and Sabatini
  2017; Liu and Sabatini 2020), frozen before TORmer answered any of them. A rule over the knowledge base calls 99 of
  them graph questions, 37 text questions and 24 outside the knowledge base; 54 are for development and 106 for the
  test. First run, with the step-18 engine:
  - development: 24 of 46 graph and text questions right; none of the 8 outside questions abstained;
  - test, counts only: 41 of 66 graph and 5 of 24 text questions right; none of the 16 outside questions abstained;
  - claims supported by the knowledge base: 46 of 49 (development) and 102 of 112 (test).

  All 54 development answers were read. 4 that the scorer calls right do not answer the question (b003, b047, b080,
  b138); every answer it calls not right is not right. The counts of right answers therefore lean high. TORmer never
  abstains: it answers every question outside its knowledge with something (item 5.1). One development answer shows
  the plan check passing a wrong mechanism: "Rheb activates mTORC1 by phosphorylation", where the plan says
  allosterically (item 5.2). Still to do: the second reader (`bench/second_reader.md`) and the agreement.

### 1.2 Symbolic parser (M)
- **Why:** since step 18 the grammar takes part of the reading. How much does the transformer add?
- **Do:** write a parser that matches a question against the grammar's frames and phrase lists (the same ones that
  datagen.py uses) and returns the same logical forms. Add an engine switch: reader = model, symbolic or both.
- **Hypothesis H1:** the transformer reads phrasings outside the grammar that the parser cannot. Earlier evidence:
  natural5 #13–22, passive phrases that are in no list, 10 of 10.
- **Measure:** the reading on natural*.py and on the benchmark, split into phrasings inside and outside the grammar.
- **Accept H1 if:** the transformer wins outside the grammar by more than the seed range. Until item 2.2 provides the
  range, report one run.
- **Status:** measured on 16 December 2026, one run (`docs/adr/008-symbolic-reader.md`). `src/tormer/language/reader.py`
  reads a question with the grammar alone; `Engine(reader=...)` picks model, symbolic or both; the default stays the
  model, so no answer changed. `python evaluation/check_reader.py --bench` measures:
  - the reader covers the grammar: of 24,000 new generated questions without typos and unrelated words, it reads
    23,964 as the generator labelled them and none wrongly; the other 36 carry two labels in the generator itself;
  - inside the grammar are 630 of 700 held-out generated questions, 183 of 304 hand-written ones and 30 of 160
    benchmark questions;
  - inside: the model reads 183 of the 183 hand-written questions right, the grammar 182; held-out generated: the
    grammar 630 of 630, the model 617;
  - outside: the model reads 94 of 121 hand-written questions right, where the grammar can only send them to the text
    (right for 57). Benchmark answers, development graph questions outside the grammar: 19 of 28 right with the model,
    13 with the grammar; test, counts only: 22 and 12 of 44;
  - `both` equals the model on hand-written and benchmark questions and gains 13 held-out generated ones.

  H1 holds in this run (37 more of 121 outside the grammar); it is accepted once item 2.2 gives the seed range. Two
  findings: the grammar gives the same words two logical forms in two places ("is there a drug for <disease>", and a
  state named alone as the cause), and the engine's approximate matching turns two words of the grammar into names
  ("regulator" into Ragulator, "acting" into actin), so that "Is AMPK a regulator of mTORC1?" is misread. That fix
  changes answers, so it joins item 1.5.

### 1.3 Ablations (M)
- **Do:** add engine switches that turn off one part at a time: the rules of steps 17 and 18, the trained search, the
  plan check, the graph (text answers only), and the text (graph answers only).
- **Measure:** answer correctness on the benchmark and on natural*.py with each part turned off.
- **Done when:** there is a table of what each part contributes, with the seed range for the parts that depend on the
  model.
- **Status:** measured on 16 December 2026, one run (`docs/adr/009-ablations.md`, `python evaluation/ablate.py`). New
  switches `check`, `graph` and `text`, all on by default, so no answer changed. What each part contributes, in right
  routes on the 304 hand-written questions and in right graph answers on the benchmark (development, test):
  - the graph: 210 routes (212 lost, 2 gained); 10 and 27 answers;
  - the text: 54 routes; 7 and 7 answers. Without it TORmer abstains on 3 of 8 and 11 of 16 questions outside its
    knowledge, against none with it;
  - the transformer's reading, against the grammar alone: 42 routes; 6 and 10 answers;
  - the rules of steps 17 and 18: 20 routes (22 lost, 2 gained), and no answer on the benchmark;
  - the trained search and the plan check: about one benchmark answer each.

  Still open: the range across seeds for the parts that depend on the model (item 2.2).

### 1.4 Baselines (M)
- **Do:**
  - BM25 over the same passages and entity cards, answering with the best sentence;
  - optionally, an outside LLM given the same passages in its prompt. The benchmark questions and the passages then
    leave the computer, but they contain no personal data.
  - Search with a biomedical encoder belongs to item 4.1.
- **Hypothesis H2:** the LLM answers more questions, while TORmer gives fewer unsupported facts and abstains correctly
  more often on questions outside its knowledge.
- **Measure:** correctness, faithfulness and abstention on the benchmark's test split.

### 1.5 The five engine fixes from natural6 (M)
- **Do:** the five fixes listed under *Next steps* in README.md, then a fresh test `natural7.py` written after the
  freeze. Item 1.2 added a sixth: no approximate name matches for the grammar's own words ("regulator", "acting").
  Items 1.1 and 1.3 added a seventh: text answers that miss the key fact (a card shown without the entity's name, one
  sentence of a passage).
- **Accept if:** development material improves without losses, and natural7 counts beat the step-18 engine, measured
  with a switch like `--before-step18`.

## Phase 2: fast, reproducible training

### 2.1 PyTorch training backend (L)
- **Why:** at 90 minutes a run, experiments with several seeds are out of reach, and rule 4 needs them.
- **Do:** write `train_torch.py` with the same model, initialisation, data order and AdamW (β 0.9/0.98, weight decay
  0.01, warm-up and cosine decay) as train.py. It exports to `out/model.json`, so the engine keeps answering in pure
  Python. Mixed precision is not used: a model of 225 thousand parameters gains nothing from it.
- **Validation:**
  - First in float64 on the CPU, against train.py: the scores of one batch, the loss, the gradient of every matrix and
    the parameters after one AdamW step. They must agree to rounding (about 1e-12), and the printed losses of the
    first few hundred steps must be identical, as they were with the compiled copy up to step 400.
  - Then float32 on CUDA: the loss curve and the evaluate numbers must stay within the range of the pure-Python runs.
- **Done when:** a 2,000-step run takes minutes on the RTX 3060 and both validations pass.
- **Status:** done on 18 December 2026; started on 17 December, before items 1.4 and 1.5, because items 1.2 and 1.3
  wait for the range across seeds of item 2.2 and items 1.4 and 1.5 need no training. `src/tormer/training/train_torch.py`
  (`docs/adr/010-torch-backend.md`); `python -m tormer train_torch --check`.
  - Validation 1 passed (float64 on the processor, PyTorch 2.16). One step agrees with train.py to rounding: the loss
    is the same, the gradients differ by 8e-16 and the weights after AdamW by 4e-15. A whole run of seed 2 prints the
    same lines as train.py up to step 1,180 of 2,000; then the fourth decimal drifts, and the run ends at a validation
    loss of 0.1985 against 0.1986, with an accuracy of 0.937 in both.
  - The pure-Python runs of the recipe on data G, the yardstick for validation 2: seed 1, validation loss 0.1441 and
    accuracy 0.953; seed 2, 0.1986 and 0.937; seed 3, 0.1394 and 0.953. Seeds 1 and 2 also differ in evaluate.py:
    wording plans with altered facts pass the check 336 against 118 times of 366, held-out readings are exact 676
    against 668 times, and hand-written questions take the right route 284 against 272 times.
  - Validation 2, in float32 on the RTX 3060, seeds 1 to 3 (17 December 2026). Each run's evaluate numbers sit next to
    those of the pure-Python run of its seed: plans with altered facts pass the check 337, 117 and 343 times (pure
    Python: 336, 118 and 335), so the backend moves a number far less than the seed does. Some numbers lie just
    outside the narrow range of three pure-Python runs, on both sides. Two point the same way on all three seeds:
    held-out readings exact 7, 8 and 4 fewer, and right routes of hand-written questions 3, 9 and 2 fewer. Three pairs
    cannot tell a float32 effect from chance; item 2.2 can (10 seeds, and float64 runs of the same seeds).
  - Validation 2 passed with 10 seeds (18 December 2026; PyTorch 2.14.1, CUDA 13.0): float32 on the RTX 3060 against
    float64 on the processor, paired by seed, no number differs in one direction more often than chance allows (sign
    tests, p of 0.29 or more). The two hints of three seeds did not hold: held-out readings are lower in 6 pairs and
    higher in 3, right routes higher in 5 and lower in 4. The float64 runs of seeds 1 to 3 end close to the
    pure-Python runs (validation loss 0.1431, 0.1991 and 0.1369 against 0.1441, 0.1986 and 0.1394).
  - A run takes 0.9 minutes on the RTX 3060, 5.7 minutes in float64 on six processor threads, and 87 minutes with
    train.py.

### 2.2 Several seeds and run records (S)
- **Do:** write a run record `out/runs/<id>.json` for every run: the code commit, the configuration, the data
  checksums printed by datagen.py, the seed, the final losses and the evaluate numbers. Add a script that trains N seeds
  and reports the median and the range. This covers the versioning of data, tokenizer, model and configuration.
  MLflow is not needed at this size; reconsider it if there are hundreds of runs.
- **Done when:** the current recipe has 10 seeds on record. Their range is the yardstick for every change to the model.
- **Status:** started on 17 December 2026. `python tools/seeds.py 1-10` trains seeds with train_torch, measures each
  with evaluate.py and writes `out/runs/<recipe>-<backend>-<dtype>-s<seed>.json`; `--record` adds a run trained
  before, and `--summary` prints the median and the range for each group of runs. datagen.py prints the checksums of
  its data. Every run is measured with the same tokenizer and trained search, so that only the transformer changes.
  The records are kept in git (`out/runs/`; the models stay out).

  Done on 18 December 2026: 10 seeds of the base recipe on record in float32 on the RTX 3060, the same 10 seeds in
  float64 on the processor, and the 3 pure-Python runs; the data checksums agree in all 23 records, and with those of
  a second computer. The 10 seeds on the graphics card, median and range:
  - validation loss 0.1528 (0.1332 to 0.2270);
  - held-out readings exact 672 of 700 (649 to 681);
  - plans with altered facts that pass the check 308 of 366 (114 to 343);
  - hand-written questions with the right answer route 278 of 304 (241 to 284).

  The range comes mostly from 3 seeds of 10, seeds 2, 7 and 8, which fail in both precisions. They pass 114 to 134 of
  the 366 plans with altered facts, against 279 or more for the other seeds, and end at a validation loss of 0.19 to
  0.23, against 0.13 to 0.16. So in 3 runs of 10 the model mostly writes what it remembers instead of what the plan
  says. The logs of seeds 2 and 3 part between steps 400 and 600, and the gap grows to the end. With a range this
  wide, the acceptance rule of item 2.4 (the median better by more than the baseline's range) cannot be met, so item
  2.3 looks at the failing seeds first.

### 2.3 The failing seeds (S)
- **Do:** train the base recipe with 4,000 steps instead of 2,000, and with a peak learning rate of 2e-3 instead of
  4e-3, 10 seeds each: `python tools/seeds.py 1-10 --recipe steps4000 --steps 4000` and
  `python tools/seeds.py 1-10 --recipe lr2e-3 --lr 2e-3`. The cosine decay stretches over the longer run, so with
  4,000 steps the learning rate also stays high for longer. The records now keep the validation loss every 200 steps.
- **Hypothesis H4:** the failing seeds learn to take the facts from the plan later than the others, not never; with
  4,000 steps fewer seeds fail. If the lower learning rate helps instead, the failure comes from steps that are too
  large early in training.
- **Measure:** the seeds that pass fewer than half of the 366 plans with altered facts (base recipe: 3 of 10), and the
  medians and ranges of `tools/seeds.py --summary`.
- **Accept if:** an arm has fewer failing seeds than the base recipe and no worse a median. Ten seeds tell 0 failures
  from 3 only weakly (Fisher's exact test, p = 0.21), so an arm that looks better gets 10 more seeds before it becomes
  the baseline of item 2.4. The acceptance rule of 2.4 is set from the spread that is left.
- **Status:** measured on 18 December 2026: seeds 1 to 10 of both arms on the RTX 3060 in float32 (commit dc207fd),
  against the 10 seeds of the base recipe.

  ![Plans with altered facts per seed in three recipes, and validation loss through training with 4,000 steps](docs/figures/seeds-2.3.png)

  Ten seeds per recipe, the same data and trained search in every run. a: plans with altered facts that pass the plan
  check; each line is one seed. b: validation loss every 200 steps, step 1 left out.

  - **4,000 steps:** no seed fails, and every seed does better than with the base recipe: all 10 seeds in validation
    loss, held-out readings, answer plans, plans with altered facts, hand-written questions read right and passage
    sentences by the model alone (sign test, p = 0.002), and 9 with 1 equal in right answer routes (p = 0.004).
    Medians, the base recipe's in brackets: validation loss 0.0769 (0.1528), held-out readings exact
    686 (672), answer plans passing the check 404 (392), plans with altered facts 344 (308), hand-written questions
    read right 284 (276), right answer routes 284 (278), passage sentence by the model alone 206 (174). Only the
    passage found first does not move (3 seeds up, 5 down, 2 equal). A run takes 1.6 minutes. 4,000 steps are 4.7
    passes over the 1.76 million training tokens, 2,000 steps 2.3.
  - **Learning rate 2e-3:** worse. 4 seeds of 10 fail (2, 5, 7 and 8), the validation loss is higher on all 10 seeds
    (median 0.2205), and fewer answer plans pass on 9 seeds of 10.
  - **H4 holds in part.** The failures come from too little training, not from steps that are too large: with half
    the learning rate more seeds fail, with twice the steps none. But the weak seeds do not catch up. Seeds 2, 7 and 8
    are the three lowest in every recipe (Spearman's rho 0.85 between the base recipe and 4,000 steps, for plans with
    altered facts); with 4,000 steps they pass 224 to 254 of the 366 plans with altered facts, against 340 to 352.
    Their validation loss parts from that of the others between steps 400 and 600, where seeds 2 and 3 parted with the
    base recipe too. From step 600 on it stays at least 7 % above the median of the others, and the ratio grows from
    1.14–1.19 at step 600 to 1.34–1.63 at step 4,000.
  - **The seed decides much of the spread,** through its initial weights or the order of its batches; which of the two
    is not known yet. Counted alone, 0 failing seeds against 3 would say little (Fisher's exact test, p = 0.21);
    compared seed by seed, the result is clear. Item 2.4 therefore compares each variant with the baseline seed by
    seed.
  - **Next, by the rule above:** 4,000 steps gets seeds 11 to 20,
    `python tools/seeds.py 11-20 --recipe steps4000 --steps 4000`. It becomes the baseline of item 2.4 unless 3 or more
    of these seeds fail, as often as with the base recipe.
- **Done on 18 December 2026.** Seeds 11 to 20 fail none either (commit bc76406), so 4,000 steps is the baseline of
  item 2.4 (`steps4000` in `tools/seeds.py`). Over its 20 seeds: validation loss 0.0746 (0.0666 to 0.1161), held-out
  readings exact 688 (668 to 692), plans with altered facts 342 (214 to 352), right answer routes 284 (272 to 288).
  Seeds 11 to 20 look like seeds 1 to 10 (plans with altered facts: medians 341 and 344, Mann–Whitney p = 0.60).
  - **A quarter of the seeds stay weak.** Seeds 2, 7, 8, 12 and 19 (5 of 20; 95 % interval 9 to 49 %) pass 214 to 266
    plans with altered facts, the other 15 pass 335 to 352, and no seed falls in between. The weak seeds also end with
    a higher validation loss (0.0955 to 0.1161 against 0.0666 to 0.0828) and fewer right routes (272 to 283 against 282
    to 288).
  - **The split shows early.** From step 600 on, the five highest validation losses are always those of these five
    seeds: at step 600 they are 1.14 to 1.23 times the median, the others 0.90 to 1.07. At step 200 nothing tells them
    apart. So a run decides between steps 200 and 600 whether it learns to take the facts from the plan well.
  - `out/model.json` stays the model of step 18 (train.py, seed 1, 2,000 steps) until item 2.4 has settled the
    architecture; then it is trained again with the final recipe.

### 2.4 Architecture experiments (M)
- **Do:** try RoPE instead of learned positions, RMSNorm instead of LayerNorm, and SwiGLU instead of the GELU
  feed-forward block, at the same parameter count. Where a switch moves the count by more than 0.5 %, the
  feed-forward width changes to keep it: RoPE drops the 8,192 position embeddings (F = 149), SwiGLU has three matrices
  (F = 85), RMSNorm drops 448 biases and keeps F = 128. Test each one alone against the baseline (`steps4000`), with
  10 seeds each: `python tools/seeds.py 1-10 --recipe rope`, and likewise `rms` and `swiglu`.
- **Hypothesis H3**, one for each component: a lower validation loss and a better reading of rare phrasings
  (check_wording's "model alone" column, natural*.py) at equal parameters.
- **Accept if:** compared seed by seed with the baseline (seeds 1 to 10 of both), the validation loss is lower on at
  least 9 of the 10 seeds (sign test, p = 0.021 or less), more seeds read the hand-written questions better than worse,
  and no number of `tools/seeds.py --summary` but the minutes of training is worse on 9 or more of the 10 seeds.
  `python tools/seeds.py --compare steps4000 rope` applies the rule. Item 2.3 showed why the median against the
  baseline's range does not work: the same weak seeds set the range in every recipe, so a change that helps every seed
  can leave the median inside the range. model.py runs all three variants already (they must run in the engine to be
  measured), so an accepted component only becomes the default of train_torch.py.
- **Not planned:** GQA. It saves key and value memory at long contexts; with 4 heads and 128 tokens there is nothing
  to measure.
- **Status:** started on 18 December 2026. The three switches are in model.py and train_torch.py
  (docs/adr/011-architecture-switches.md), off unless a run turns them on. For the base and every variant, the batched
  pass of PyTorch and the token-by-token pass of model.py give the same loss to rounding. `tools/seeds.py` knows the
  recipes `rope`, `rms` and `swiglu` (4,000 steps each) and compares a recipe with the baseline seed by seed
  (`--compare`). The minutes of training are left out of the rule: a variant may cost time without being worse.

## Phase 3: knowledge

### 3.1 Standard identifiers (S)
- **Do:** give each of the 110 entities its identifiers: UniProt for proteins, ChEBI for molecules and drugs, GO for
  processes and compartments, and an ontology ID for diseases. Check every one against its database and store it in
  kb.py.
- **Done when:** the coverage is reported and every identifier has been checked.

### 3.2 Relation types (M)
- **Why:** `part` now counts as a positive step from a component to its complex, unless the component has its own
  signed edge to that complex, as PRAS40 and DEPTOR do. The rule is implicit and leaves gaps: "What happens to mTORC1
  when Raptor is absent?" finds nothing in the graph.
- **Do:** use three families of relations:
  - structural: part of, located at;
  - functional: activates, inhibits, phosphorylates, binds;
  - causal: a component required for the complex's activity, with its sources.

  Perturbation routes then use only explicit causal and functional edges.
- **Hypothesis H4:** answers to perturbation questions (a gene knocked out, a drug) agree with the reported outcome
  more often.
- **Measure:** the benchmark questions whose outcome is reported in a paper (item 1.1).

### 3.3 Evidence at the level of sentences (L)
- **Why:** 98 of the 102 papers were read only as abstracts. An edge says which papers support it, but not where.
- **Do:** for each edge, record the supporting statement as a short paraphrase rather than a long quotation, its place
  in the paper (section, figure), the experimental system and how the paper was read. Start with full texts for the
  edges that answers use most.
- **Measure:** the share of edges with sentence-level evidence, and a second reader's audit of 30 random edges.
- **Done when:** every edge behind the benchmark's answers has its evidence.

### 3.4 Biological context (M)
- **Do:** give each edge the species, the cell type or tissue, and the conditions. The current `cond` notes become
  these fields. Answers show the context, and a question can ask for one.
- **Hypothesis H5:** questions that depend on context are answered correctly more often, and there are fewer wrong
  generalisations.
- **Needs:** item 3.3, because the context comes from full texts.

### 3.5 Contradictions and uncertainty in reasoning (M)
- **Do:** keep edges of opposite sign from different contexts side by side. The route search reports competing routes
  with their weights, and an answer can say that the sources disagree, giving both sides.
- **Hypothesis H6:** on benchmark questions with a known disagreement, the answer names both sides instead of one.
- **Needs:** items 1.1 and 3.4.

### 3.6 Decision: importing outside resources (L; the decision itself S)
- **Options:** SIGNOR, OmniPath, Reactome and UniProt, as versioned snapshots, through a pipeline: download, normalise
  the identifiers, remove duplicates, validate, and merge with the hand-made graph, with every edge marked by its
  source.
- **Consequences:**
  - The tokenizer has one token per entity, and the grammar and the model size are tuned to 110 entities. Thousands of
    edges therefore mean new data, a new training run and probably a larger model.
  - Each resource's licence limits how the merged knowledge can be shared.
- **Hypothesis H7:** the benchmark's coverage rises with no loss of correctness on the questions answered now.
- **Also decided here:** RDF, OWL, SPARQL and SHACL. They pay off when the graph is exchanged with standard resources,
  not at 166 edges.

## Phase 4: search

### 4.1 Comparing search methods (M)
- **Do:** compare these methods with each other:
  - exact search against HNSW (recall at 1, 3 and 10; with fewer than 200 records HNSW should match exact search);
  - BM25 alone;
  - the hybrid vectors;
  - the trained search;
  - their fusion.

  As outside baselines, add a biomedical sentence encoder and a cross-encoder re-ranker.
- **Measure:** the first hit and the first three on the 345 held-out questions, on natural3.py and on the benchmark's
  text questions.
- **Hypothesis H8:** a biomedical encoder fixes the misses caused by synonyms, which the trained search does not learn.

### 4.2 GraphRAG (M)
- **Do:** re-rank passages by their links to the edges of the answer's route and to the question's entities. For a
  graph answer, attach the passage and the evidence (item 3.3) of each edge on its route.
- **Measure:** as in 4.1, and for graph answers, the share of route edges with an attached passage.

## Phase 5: trust and product

### 5.1 Calibration and abstention (M)
- **Fact:** the model is also wrong at 99% (held-back question #10 of natural.py), so better probabilities alone will
  not catch systematic misreadings.
- **Do:**
  - Build reliability tables for the intent probability on development material.
  - Abstain when the two readers disagree (the transformer and the symbolic parser of item 1.2), when the evidence
    contradicts itself (item 3.5), or when both the graph and the text come back empty.
- **Hypothesis H9:** abstaining when the readers disagree raises the correctness of the questions answered by more
  than it lowers their coverage.
- **Measure:** correctness against coverage (a risk-coverage curve) on the benchmark.

### 5.2 Audit of the answer check (S)
- **Fact:** the check already compares structure: the entities, the phosphorylation sites and the signed verbs, in
  order. The measured problem is 15 of 409 sentences rejected, for which the planner's sentence is shown instead.
  Whether the check lets wrong sentences through has never been measured.
- **Do:** read 100 accepted sentences by hand, half of them for plans with altered facts.
- **Redesign only if:** more than 1 to 2% of the accepted sentences are wrong.

### 5.3 Route view on the page (S/M)
- **Do:** show the route of a graph answer as a small diagram, an SVG that the page draws itself. It shows the
  entities, the signed edges, the conditions, the sources of each edge, and the notes of rules that changed the
  reading.
- **Measure (optional):** with and without the view, a few people answer the question "can you tell why the system
  says this?".

### 5.4 Performance (S)
- **Do:** write a script for the p50 and p95 time of each stage (linking, reading, solving, wording, search) and the
  memory used. GPU memory matters only for item 2.1. The time to first token and tokens per second matter little for
  answers of one or two sentences.

### 5.5 Deployment, only when there are users (M)
- **Do:** keep the standard-library server as the default. Add an optional API adapter (FastAPI), a Dockerfile and
  structured logs. Streaming is not planned, because answers are one or two sentences.
- **Privacy:** people type health details into boxes like this one. The logs therefore keep times, stages and error
  codes, never the text of questions, for a short time only, and the page says what is stored.

## Milestones

| milestone | items | what it shows |
|---|---|---|
| M0 Foundations | 0.1 to 0.6 | engineering practice; identical outputs after the move |
| M1 Honest numbers | 1.1 to 1.5 | where TORmer stands against baselines; what each part contributes |
| M2 Fast experiments | 2.1 to 2.4 | a model built from scratch and validated against a standard framework; architecture chosen on evidence |
| M3 Knowledge | 3.1 to 3.5; 3.6 as a decision | knowledge-graph engineering, evidence, context |
| M4 Search | 4.1, 4.2 | retrieval engineering |
| M5 Trust and product | 5.1 to 5.5 | a neurosymbolic system that knows when not to answer |
