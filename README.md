# TORmer

[![CI](https://github.com/lysyloxidase/tormer/actions/workflows/ci.yml/badge.svg)](https://github.com/lysyloxidase/tormer/actions/workflows/ci.yml)

A small question-answering system about the mTOR signalling pathway, built from scratch. It has a knowledge base, a
knowledge graph, a tokenizer and a vector database. It has a decoder-only transformer with its own training code, a
trained search, answers from the graph (KAG) and from text passages (RAG), and a web page. Everything is plain Python
with the standard library only. It needs no packages, no outside services and no GPU.

> **A study project, not medical advice.** Answers come from a hand-built graph of 166 relations and 74 short
> passages. A model of 225 thousand parameters reads each question, and it can misread one. 98 of the 102 source
> papers were read only as abstracts, and every answer that uses them marks them "(not read in full)". Before you rely
> on an answer, check the route and the sources shown under it. Do not type personal or health details into the page.

## Where the project stands (15 December 2026)

The course ended with step 18; the work now follows ROADMAP.md (see also *Next steps*). The current model was
trained on data version G with seed 1. The engine is the step-18 version. `python evaluation/evaluate.py --final` gives:

| measurement | result |
|---|---|
| synthetic held-out questions read into the exact logical form | 676 of 700 (intent right in 683) |
| held-out answer plans worded by the model and passing the check | 394 of 409 |
| answer plans with altered facts, passing the check | 336 of 366 |
| answering sentence picked from a passage (word-overlap rule) | 333 of 345 (the model alone: 173) |
| right passage found for a text question: first hit / in the first three | 204 / 275 of 345 |
| natural.py, development half: read / route | 40 / 40 of 40 |
| natural.py, held-back half: read / route | 38 / 39 of 40 |
| natural2.py: read / route | 77 / 76 of 80 |
| natural4.py: read / route | 54 / 57 of 60 |
| natural5.py: read / route | 40 / 46 of 50 |
| natural6.py, the last fresh test (revealed): read / route | 28 / 26 of 34 (24 / 24 with the step-17 engine) |

*Read* means the question became the right logical form. *Route* means the answer took the right way: the graph with
the right reading, or the right passage for a text question. A route can be right when the reading is not. For example,
a "why" question goes to the text even if the model misread it.

The focused checks are also passing. `check_wording.py`: every family is full once the wording rules apply.
`check_passive.py`: 560 of 560. `check_text.py`: every family of "why" questions is answered from the text, 40 of 40.

## How a question is answered

```
question
  -> entity linking: names, synonyms, inflections, typos                      text.py, engine.py
  -> the transformer reads the question into a logical form, token by token,
     choosing only what the question grammar allows                           engine.py
  -> graph question (KAG): the solver runs the logical form on the graph;     solver.py, graph.py
     the realizer turns the result into a prompt; the transformer words       realizer.py
     the answer; the wording is checked against the plan, and a sentence
     that fails is replaced by the planner's own
  -> text question (RAG): vectors with an HNSW index, BM25 and the trained    vectordb.py, retriever.py
     search, fused by rank, find a passage; the answering sentence is
     picked by word overlap
  -> the answer with its route or passage, the sources, and a note for
     every rule that changed the reading                                      app.py
```

These rules sit on top of the model, and each one leaves a note in the answer:

- the model is unsure of the intent (below 50%): the text passages answer instead of the graph;
- a question that asks "why" or "how come" is answered from the text (step 17);
- the model is unsure of the sign ("activates" or "inhibits") or the direction: both lists or both directions;
- a perturbation question takes its direction from the grammar's own phrase next to the entity, for example
  "X is missing" means down (step 18);
- a question that starts with "by what", "by which" or "by whom" is read only as a list of regulators, the kinases
  of something, or a text question (step 18).

Why each rule is there, what it was measured to do and where it fails is in the decision records: reading in
`docs/adr/003-reading.md`, the check of the model's sentences in `004`, the rules above in `005`, search in `006`,
and the data versions that were not adopted in `007`.

## Files

```
pyproject.toml              the package and its one command, tormer (no dependencies)
src/tormer/
  knowledge/kb.py           the knowledge: 110 entities, 166 signed relations, 74 passages, 102 references (no code)
  knowledge/base.py         loads and checks the knowledge base; shared helpers
  graph/graph.py            the graph: signed routes, feedback loops, how a perturbation spreads, PageRank
  reasoning/solver.py       runs a logical form on the graph and returns an answer plan
  reasoning/rules.py        the rules applied while a question is read: why, wording, by what
  language/text.py          normalisation, entity linker, tokenizer (one token per entity and site, BPE for the rest)
  language/grammar.py       the question grammar that the training questions are built from (no code)
  language/reader.py        the symbolic reader: the grammar alone reads a question (roadmap 1.2)
  language/realizer.py      answer plan -> prompt for the model, and reference sentences
  retrieval/vectordb.py     hybrid embeddings, HNSW index, BM25, rank fusion
  retrieval/retriever.py    the trained search, a third ranking for text questions
  model/model.py            the transformer: decoder-only, layer norm before each block, shared embeddings
  training/datagen.py       tokenizer and training data for four tasks: parse, kag, rag, lm
  training/train.py         training by hand: forward and backward pass, AdamW, several processes
  training/train_torch.py   the same training in PyTorch, for the graphics card (roadmap 2.1; PyTorch installed by hand)
  engine.py                 the whole pipeline
  api/app.py                the web page, a small local server
  paths.py                  where the generated files live (out/)
  __main__.py               the commands: python -m tormer ...
evaluation/
  evaluate.py               the main measurement
  check_*.py                focused checks: signs, passive, search, text questions, wording, the two readers
  ablate.py                 what each part contributes: every part turned off in turn (roadmap 1.3)
  natural*.py               questions written by hand, each with the reading it should get
tools/make_reference.py     saves every measurement as a reference, and compares two references
tools/seeds.py              several seeds of a recipe: train, measure, record in out/runs/, median and range
out/runs/                   the run records (roadmap 2.2): commit, configuration, data checksums, losses, numbers
reference/step18/           the measurements of the state after step 18, with the training log and data counts
docs/adr/                   decision records (ADR-001 to ADR-010)
tests/                      the tests (pytest) and the stored results they compare with (tests/data/)
bench/                      the benchmark: 160 questions from two review papers, frozen, and their scorer
.github/workflows/ci.yml    CI: ruff, mypy, pytest and the reference measurements, on every push
out/                        generated: tokenizer, data, model.json, retriever.json, eval.json
LICENSE                     MIT
```

## Running it

Python 3.12 or newer (it uses `math.sumprod`). Once, from the project folder, install the package in editable mode.
It has no dependencies; the command only makes `tormer` importable and points it at this folder:

```
python -m pip install -e .
```

Everyday use, from the project folder:

```
python -m tormer app                                       then open http://127.0.0.1:8000 (Ctrl+C stops it)
python -m tormer ask "How does insulin act on mTORC1?"     one question, with everything that led to the answer
python -m tormer ask                                       ask questions in the terminal
python -m tormer ask --reader both "Is AMPK a regulator of mTORC1?"   the grammar reads first (model, symbolic, both)
```

`python -m tormer` lists all commands. If the folder with Python's scripts is on your PATH, `tormer app` works too.

Rebuilding everything from scratch. The times are for a 6-core i5-12400F:

```
python -m tormer.knowledge.base     each part checks itself; likewise tormer.graph.graph, tormer.language.text, ...
python -m tormer datagen            tokenizer and data -> out/ (59,534 sequences, 1,803,303 tokens)
python -m tormer train --check      gradient check on a tiny model
python -m tormer train              about 90 minutes; python -m tormer train --resume continues an interrupted run
python -m tormer train_torch        the same in PyTorch, on the graphics card; train_torch --check compares it with train.py
python tools/seeds.py 1-10          ten seeds with train_torch, each measured and recorded in out/runs/ (roadmap 2.2)
python tools/seeds.py 1-10 --recipe rope     the same for a recipe of roadmap 2.3 or 2.4 (rope, rms, swiglu, ...)
python tools/seeds.py --compare steps4000 rope   a recipe against the baseline, seed by seed (roadmap 2.4)
python -m tormer retriever          about 3 minutes
python evaluation/evaluate.py --final
```

Keep a copy of `out/`, above all `model.json` and `retriever.json`: a training run takes 90 minutes. With the same
data and seed, training repeats a run exactly on the same computer.

`train_torch` needs PyTorch, which TORmer does not install (ADR-010). For an NVIDIA graphics card, take the pip
command from https://pytorch.org/get-started/locally/ (Stable, your system, Pip, Python, the newest CUDA your driver
supports); `torch` is the only package needed, not torchvision or torchaudio.

To check that a change kept every result: `python tools/make_reference.py <name>`, then
`python tools/make_reference.py --compare step18 <name>`.

Development tools (ADR-001 allows them; the package itself never imports them):

```
python -m pip install -e ".[dev]"     ruff, mypy and pytest, at the versions fixed in pyproject.toml
python -m ruff check                  linting
python -m mypy                        type checking
python -m pytest                      the tests, about 15 seconds
```

The tests (`tests/`) check the routes of the graph and their signs, the solver's plans, the tokenizer, the search
index, the model's forward pass, a gradient check of the training code, the rules of the engine, the symbolic reader
against the generator, the PyTorch trainer against train.py (when PyTorch is installed), and the full answers to 50
fixed questions. `tests/data/` holds the stored results: the net sign of the route between every two entities, the 50
answers, the model's scores on one input, and what train.py printed in two training runs. When a change is meant to alter them, run
`python tests/make_data.py` and read the diff of `tests/data/` before you commit. On every push, GitHub Actions runs
ruff, mypy and pytest on Python 3.12 and 3.13, repeats the measurements of `reference/step18`, and checks the PyTorch
trainer against train.py on the processor (`.github/workflows/ci.yml`).

## The model

| | |
|---|---|
| architecture | decoder-only transformer; 3 layers, width 64, 4 heads, feed-forward 128 |
| context, vocabulary | 128 tokens, 1,841 tokens |
| parameters | 225,216 |
| training | 2,000 steps of 2,048 tokens, AdamW, learning rate 4e-3, seed 1 |
| current run | loss 0.1149, validation loss 0.1441, validation token accuracy 0.953; 93 minutes |

## How to test changes

The numbers above stay honest only under this discipline:

1. Decide only on development material. That is `natural.py` to `natural6.py` (all revealed by now) and the
   generator's held-out sets.
2. Freeze a change first. Only then write a fresh test by hand (the next one is `evaluation/natural7.py`), so that the test cannot
   shape the change.
3. `python evaluation/evaluate.py --final` reports only how many test questions come out right. For an engine change, measure the
   old reading too: `--before-step18` is the pattern, and a later change can get a switch like it.
4. Run `--reveal` once, at the very end. After that the test is development material, and the next change needs a new
   one.

## Known limitations

- **"By what" questions** can still slip to the text (natural6 #17, #18, #21; natural5 #27, #28). Questions about a
  mechanism that start with "by what / by which" find the wrong passage (natural6 #22, #24). See *Next steps*.
- **Direction edge cases.** "after rapamycin treatment is stopped" is read as up, because the phrase "X treatment"
  decides. "in cells treated with X" matches no phrase of the grammar, so the model decides alone.
- **Text questions without "why"** whose skeleton looks like a graph question are read as graph questions. Examples
  are natural5 #44, #45 and #49. The generator adds such context to graph questions on purpose, so the model cannot
  tell them apart.
- **Readings still wrong on development material**, for example: "What role does Rheb play in mTORC1 activation?" (read
  as a perturbation), "Could you explain how insulin ends up inhibiting the TSC complex?" (a perturbation instead of
  an effect), "Which complex contains Rictor?" (text instead of the graph), "Is ULK1 phosphorylated and activated by
  AMPK?" (a phosphosite question).
- **Search.** The right passage comes first for 204 of 345 held-out questions, and is in the first three for 275. The
  trained search does not learn synonyms.
- **The model's own sentence** fails the check for 15 of 409 answer plans. The planner's reference sentence is then
  shown instead.
- **The knowledge** rests mostly on abstracts (98 of 102 papers), so a fact can be out of date or miss its conditions.
- **A quarter of the training runs are weak.** With the recipe of step 18 (2,000 steps), 3 runs in 10 fail: the model
  mostly writes what it remembers instead of what the plan says (114 to 134 of 366 plans with altered facts pass the
  check, against 279 or more). With 4,000 steps none of 20 fails, but 5 of 20 seeds still lag behind (214 to 266
  against 335 to 352), and the split shows by step 600 (roadmap 2.2 and 2.3). `out/model.json` is seed 1 of step 18,
  a good one.
- **TORmer never abstains.** A question outside its knowledge is answered from the nearest passage. With answers from
  the passages switched off, it abstains on 14 of the 24 such benchmark questions (roadmap 1.1 and 1.3).
- **Two words of the grammar become names.** The approximate name matching turns "regulator" into Ragulator and
  "acting" into actin, so "Is AMPK a regulator of mTORC1?" is read as the complexes of AMPK (found in roadmap 1.2).

## Next steps

These are planned and change only the engine: no new data and no training. The first five come from misses on
natural6, which is development material now; the sixth from the symbolic reader (roadmap 1.2); the seventh from the
benchmark (roadmap 1.1 and 1.3):

1. **"By what", passive.** The model tends to read "By whom is the TSC complex switched off?" backwards, as what
   the TSC complex switches off, often with 80 to 100%. Once that reading is excluded, the regulators and the text each keep below
   1%, so the choice between them is accidental. The fix: count the backwards reading as the list of regulators, and
   offer no text for "by what ... is Y ...ed?".
2. **"By what mechanism / which route does X ... Y?"** should give the effect of X on Y from the graph. The text should
   answer only when the graph has nothing.
3. **A direction phrase used as the subject of a clause** ("X treatment is stopped") should not decide the direction;
   the model should.
4. **Derived phrases** should also count: the participle without "are" ("in cells treated with X"), and the short
   parts of whole-question frames ("in X-deficient cells", "in cells lacking X").
5. **The read-out.** When a perturbation question names exactly one other entity, that entity is the read-out. This
   holds for all 38 such development questions.
6. **The grammar's own words are not names.** Approximate name matching should skip the words of the grammar
   ("regulator", "acting"); found by the symbolic reader (roadmap 1.2).
7. **Text answers that miss the key fact.** An entity card is shown without the entity's name, and a passage answer
   is one sentence, which often misses the fact. Without the transformer, the whole card answers 3 more development
   text questions of the benchmark (roadmap 1.3).

After that: check on development material, write `natural7.py`, measure, and reveal.

The longer plan, with a hypothesis, a measure and an acceptance rule for each item, is in `ROADMAP.md`.

## Lessons

- **Training runs differ by chance on rare phrasings.** This run and a compiled copy of the trainer used the same data
  and seed. They were identical up to step 400 and then drifted apart through rounding. On "when cells are given X",
  one read 40 of 40 questions right and the other 8. Judge a data change on more than one run. Where the grammar already
  knows the answer, let it decide during reading (step 18).
- **Teaching "By what is Y activated?" with more training questions** moved the errors to "What is activated by X?".
  Data versions F and F2 were rejected for this.
- **Being in the data is not enough for a rare phrase.** The direction phrases were there about 17 times each, and
  runs still disagreed on them. The passive became stable only after many more examples (steps 15 and 17).
- **A wider model (96)** memorised facts, so plans with altered facts collapsed, and it took twice the time.
  3,000 steps gave small, uneven gains.
- **A looped transformer** (one block repeated) was not better at equal compute.
- **Synonyms from the transformer's embeddings** did not help search. The embeddings also group opposites: activate
  and inhibit have a cosine of 0.73.
- **A "see also" passage under text answers** helped 1 question of 9.

## Course history

| steps | what was added |
|---|---|
| 1-12 | the parts in order (knowledge base, graph, text, vector database, solver, realizer, data, model, training, engine, measurement, page), then fixes A-C after the first measurements: both lists when the model is unsure of the sign (A), plainer verbs in the generated questions (B), both directions when it is unsure of the direction (C) |
| 13 | test natural2; an experiment with more ways to ask (data version D) was not adopted |
| 14 | search: a small penalty for entity cards; test natural3 |
| 15 | effect questions in the passive (data E2); test natural4 |
| 16 | the trained search (`retriever.py`) |
| 17 | "why" questions go to the text; passive phrases outside the verb lists (data G); test natural5 |
| 18 | direction from the grammar's phrases, the "by what" rule (engine only); test natural6 |
| roadmap 0.1-0.3 | the decision on dependencies, a reference of every measurement, the package layout |
| roadmap 0.4a | ruff and mypy; the reading rules moved to `reasoning/rules.py` |
| roadmap 0.4b, part 1 | type hints in knowledge, graph, reasoning, language/text and the commands; mypy strict there |
| roadmap 0.4b, part 2 | type hints in the realizer, the search and the model |
| roadmap 0.4b, part 3 | type hints in the training code, the engine and the page; mypy strict for the whole package |
| roadmap 0.4c, part 1 | entities, passages, references and graph edges as dataclasses (`docs/adr/002-records.md`) |
| roadmap 0.4c, part 2 | search states, routes, effects, mentions, search records and hits as dataclasses |
| roadmap 0.4c, part 3 | typed logical forms, plans and answers; mypy rejects fields that a class does not declare |
| roadmap 0.5 | 121 tests with pytest, and CI on GitHub Actions |
| roadmap 0.6 | MIT licence; decision records for the reading, the checks, the rules, the search and data F and F2 |
| roadmap 1.1, part 1 | the benchmark: 160 questions from two reviews, frozen, and its scorer (`bench/`) |
| roadmap 1.2 | the symbolic reader and the switch `reader` (model, symbolic, both); hypothesis H1 measured on one run |
| roadmap 1.3 | switches `check`, `graph` and `text`; the ablation table (`evaluation/ablate.py`), one run |
| roadmap 2.1, part 1 | the PyTorch training backend, the same run as train.py in float64 up to step 1,180 |
| roadmap 2.1 and 2.2 | 10 seeds on record, each trained in under a minute on the graphics card; 3 of 10 fail |
| roadmap 2.3 | 4,000 steps: no seed fails in 20, every seed of 10 better than with 2,000; the baseline of item 2.4 |
| roadmap 2.4, part 1 | switches for RoPE, RMSNorm and SwiGLU in model.py and train_torch.py; `seeds.py --compare` |

## Licence

The code, the knowledge base and the trained files in `out/` are released under the MIT licence (`LICENSE`). The 74
passages in `kb.py` were written for this project, and each one names the papers its statements rest on. The 102
references are citations: first author, year, journal, title, PMID and DOI, so that every source can be found. The
papers themselves are not part of the project and stay under their publishers' terms.
