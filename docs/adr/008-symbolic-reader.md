# ADR-008: the symbolic reader and the reader switch

- **Status:** accepted; decided in roadmap item 1.2 on 16 December 2026
- **Roadmap item:** 1.2

## Context

The transformer learnt to read questions from generated ones, and every generated question comes from a frame of
`language/grammar.py`. Since step 18 the grammar also takes part in reading: its phrases decide the direction of a
perturbation (ADR-005). So how much does the transformer add to the grammar it was trained on? To answer that, the
grammar needs a reader of its own, one that uses no model at all.

## Decision

1. **A reader made of the grammar** (`language/reader.py`). Every frame becomes a regular expression with the logical
   form that `datagen.py` gives it, and with the kinds of entity that `datagen.py` puts into its slots (a disease for
   `DIS`, a compartment for "what is at Y", and so on). Before it matches, the reader undoes what `datagen.py` adds
   around a frame: a prefix, a suffix, a third entity at the end, filler words, an article before a name, a word after
   a name ("activity", "protein"), contractions, case and punctuation. It does not undo typos or the unrelated words
   that `datagen.py` puts into a few questions: those questions count as outside the grammar.
2. **Names inside the grammar's own words.** The engine links "in tumors" and "at the lysosomal surface" to entities,
   and matches "regulator" (Ragulator) and "acting" (actin) to entities approximately. A name made of the grammar's own
   words is therefore read both as a name and as those words.
3. **Every reading counts.** A question gets every distinct logical form that some frame gives it. One: the grammar's
   reading. None: the question is outside the grammar. Two or more: the grammar itself is ambiguous there.
4. **The switch** `Engine(reader=...)`, also `python -m tormer ask --reader ...` and `python bench/score.py --reader ...`:
   - `model`, the default: the transformer reads, as before this item;
   - `symbolic`: the grammar alone. Where it has no single reading, the answer comes from the text passages, with a
     note;
   - `both`: the grammar where it has exactly one reading, the model otherwise, with a note saying why.
5. **Copies, checked.** The reader repeats five things that `datagen.py` defines: the nouns and the words that may
   follow a name, the one open frame that is an effect question, the frame words and the content words of the open
   slot. `tests/test_reader.py` checks that they still agree, so the reader can stay in the language layer and need not
   import the training code.

## Measured (16 December 2026, one model)

With `python evaluation/check_reader.py --bench`:

- **The reader covers the grammar.** Of 24,000 newly generated questions, with the generator's typos and unrelated
  words switched off, it reads 23,964 exactly as the generator labelled them and none wrongly. The other 36 have two
  labels in the generator itself (see Consequences).
- **Inside the grammar** are 630 of the 700 held-out generated questions, 183 of the 304 hand-written questions
  (`natural.py` to `natural6.py`) and 30 of the 160 benchmark questions.
- **Inside the grammar** the model reads all 183 hand-written questions right and the grammar 182. Of the 630 held-out
  generated questions, the grammar reads 630 right and the model 617.
- **Outside the grammar** the model reads 94 of the 121 hand-written questions right. The grammar can only send them to
  the text passages, which is right for 57. On the benchmark, the development graph questions outside the grammar get
  a right answer 19 times of 28 with the model and 13 times with the grammar (test, counts only: 22 and 12 of 44).
- `both` gives the same readings as the model on the hand-written questions and the same benchmark counts; it reads
  13 more held-out generated questions right.

## Consequences

- **The default stays the model.** `both` gains only on generated questions, which nobody asks. With `symbolic` or
  `both`, every reading keeps what the grammar found (`Reading.grammar`), for item 5.1, which plans to abstain when
  the two readers disagree.
- **Hypothesis H1 holds in this run:** outside the grammar, the transformer reads 37 more of 121 hand-written questions
  right than the grammar can. It counts as accepted once item 2.2 gives the range across seeds.
- **The grammar is ambiguous in two places**, and the training data carries both labels: "is there a drug for
  <disease>" (the drugs for it, or the disease's record) and a state named alone as the cause ("what does hypoxia do
  to X": the effect of hypoxia, or raising it). For "Is there a drug for LAM?" the model is split 52 to 48.
- **Two words of the grammar become names in the engine** through its approximate matching: "regulator" (Ragulator)
  and "acting" (actin, the cytoskeleton). The training data links exact names only, so the model never saw this.
  "Is AMPK a regulator of mTORC1?" is read as the complexes of AMPK, and "Does Akt activate mTORC1 by acting on the TSC
  complex?" as a claim about the cytoskeleton. The fix changes answers, so it goes with the engine fixes of item 1.5
  and their fresh test.
