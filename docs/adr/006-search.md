# ADR-006: search: rank fusion, the card penalty and the trained search

- **Status:** accepted; the hybrid search in steps 4 and 10, the card penalty in step 14, the trained search in
  step 16; recorded on 16 December 2026
- **Roadmap item:** 0.6

## Context

Text answers come from 184 records: 74 passages and the cards of 110 entities. The right record has to come first,
because the engine answers from the first one. Questions name entities, and their verbs are worded freely.

## Decision

1. **Hybrid search with rank fusion** (`vectordb.py`). A vector of hashed character n-grams, entity dimensions and the
   mean of the transformer's token embeddings goes into an HNSW index, beside BM25. The rankings are fused by
   reciprocal rank (k = 60).
2. **Two boosts from the graph** (`Engine.retrieve`, `boost` = 0.001 and 0.002): a record gains for every entity it
   shares with the question (squared), and for its closeness in the graph to those entities (personalised PageRank).
3. **The card penalty** (step 14, `card_penalty` = 0.001). An entity card is short and names its entity, so it came
   first too often. A question that asks for a definition is answered from the card anyway (ADR-003). Chosen on
   development data before `natural3.py` was written. Variants of the rank fusion changed the first hits by 1 to 3;
   the penalty added 60 to 75 first hits of 1,500 training questions, 1 to 5 of 345 held-out ones, and 2 of 16
   hand-written text questions (13 to 15), on five models.
4. **The trained search** (step 16, `learned`, `retriever.py`). It has its own copy of the transformer's token
   embeddings, weighted by the records' idf. A question and a record are each the sum of their tokens, compared by
   cosine. It is trained for 2,000 steps on generated questions to pick the right record among all 184. Its ranking
   enters the fusion as a third list.

## Consequences

- Step 18, the user's model (`reference/step18/check_search.txt`), first hits without and with the trained search:
  held-out generated questions 189 and 204 of 345, training questions 905 and 1,038 of 1,500, hand-written text
  questions 15 and 15 of 16, natural3 14 and 13 of 20, natural4 20 and 20 of 22, natural5 19 and 20 of 20.
- The trained search helps the generated questions and does not help new hand-written ones: when it was introduced,
  its first hits on `natural4.py` went from 20 to 19 of 22. It learns which words and entities belong to which record,
  not synonyms: in its embeddings "block" ends up near "strengthens".
- k = 60 and the two boosts date from the first version of the search, and the boosts were never tuned on their own.
  The entity bonus can put a wrong passage first: it did so for `natural2.py` #45.
- Roadmap item 4.1 compares the methods one by one, with outside baselines.

## Alternatives

- **Synonyms from the transformer's embeddings:** not adopted. They also group opposites: activate and inhibit have a
  cosine of 0.73.
- **Mapping every signed verb to "activate" or "inhibit" before searching:** not adopted. First hits went from 911 to
  904 of the training questions and from 187 to 183 of the held-out ones; hand-written questions stayed at 15 of 16,
  and natural3 went from 15 to 16 of 20.
- **A "see also" passage under graph answers:** not adopted; it helped 1 question of 9 and added noise to 3 of 162.
