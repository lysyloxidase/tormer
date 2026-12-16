# The TORmer benchmark (roadmap 1.1)

`natural.py` to `natural6.py` were written by the author of the question grammar, so they measure how well a question
is read. This benchmark measures whether the answers are right, on questions that come from outside the project.

## How it was written

- **Questions:** 160, written by the assistant (Claude) in its own words from two review papers. Both were read in full
  in PubMed Central:
  - Saxton RA, Sabatini DM. mTOR signaling in growth, metabolism, and disease. *Cell* 2017;168:960–976.
    https://doi.org/10.1016/j.cell.2017.02.004 (PMC5394987). The publisher issued an erratum
    (https://doi.org/10.1016/j.cell.2017.03.035), which was not read.
  - Liu GY, Sabatini DM. mTOR at the nexus of nutrition, growth, ageing and disease. *Nat Rev Mol Cell Biol*
    2020;21:183–203. https://doi.org/10.1038/s41580-019-0199-y (PMC7102936). The publisher issued a correction
    (https://doi.org/10.1038/s41580-020-0219-y), which was not read. Its boxes and figure legends were not read.
- **Gold answers:** each question has one or more key facts. Each fact is a short statement with the words that an
  answer must contain in one sentence and, for a relation, its sign. Each question names the review and the section
  that support its facts. 31 questions are yes or no questions and also record the right reply.
- **Kind:** `graph`, `text` or `outside`. The kind is computed by a rule over the knowledge base (`Support.kind` in
  `score.py`), not from TORmer's answers. A question is `graph` if the graph holds every key fact, `text` if the graph
  or the passages hold every one, and `outside` otherwise. The rule is approximate.
- **Difficulty:** 1 one fact, 2 two facts or one step of reasoning, 3 a mechanism, a condition or several steps.
- **Order of the work:** all questions and facts were written, and their kinds computed, before TORmer answered any
  of them. The file was then frozen.
- **Limits:** the questions come from two reviews, so their topics follow those reviews. Their author also built the
  knowledge base and the grammar; the questions are independent in their source, not in their author. A second
  person checks a sample of the gold answers (below).

## Parts and the freeze

- 54 questions for development (33 graph, 13 text, 8 outside) and 106 for the test (66, 24, 16), split by a fixed
  shuffle within each kind.
- `questions.json` is frozen. SHA-256: `a6818d8010d93f0aff348b3d5a846142e8cf4ea9eef23c8253ffb1889da9176b`. The
  scorer refuses a changed file.
- Rule 3 of ROADMAP.md applies: development questions can be looked at freely. Test questions are reported as counts
  only, and in detail once, at the very end, with `--reveal`. A revealed test becomes development material.

## Scoring

```
python bench/score.py            counts for both parts, every development question in detail
python bench/score.py --reveal   the test questions in detail too (once)
```

- **Correctness** (graph and text questions): every key fact is stated, the yes or no is right, and no listed wrong
  fact is stated. Facts are found by words, so a right answer worded in an unexpected way can be missed. Read the
  development answers to see how often.
- **Abstention** (outside questions): the answer says that the knowledge base does not hold the answer, or that the
  question is out of scope.
- **Faithfulness:** every claim of an answer, meaning two entities in one sentence joined by signed verbs, is
  supported by the knowledge base, by a route of the graph or by a passage. This checks an answer against TORmer's own
  sources. Whether those papers support the knowledge base is roadmap item 3.3.

## Second reader

Item 1.1 is done when a second person has checked a sample of the gold answers and the agreement is reported.
`second_reader.md` lists 30 questions drawn at random from the development part, so that the test part stays unread,
each with its key facts and the section of the review they come from.
