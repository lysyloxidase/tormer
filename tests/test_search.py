"""The search: the HNSW index against exhaustive search, and passages found for fixed questions."""
from math import sqrt, sumprod

from tormer.knowledge.base import Rng
from tormer.retrieval.vectordb import HNSW


def test_index_finds_what_exhaustive_search_finds(eng):
    """With 184 records, the index must return exactly the five nearest records for every query."""
    db, missed, total = eng.vdb, 0, 0
    for r in db.recs:
        qv = eng.emb.embed(r.text[:60], True)
        exact = {i for i, _ in db.hnsw.exact(qv, 5)}
        missed += len(exact - {i for i, _ in db.hnsw.search(qv, 5, 64)})
        total += len(exact)
    assert total > 900 and missed == 0


def test_neighbour_heuristic_on_clustered_points():
    """On 2,000 points in 50 tight clusters, keeping diverse neighbours (the heuristic of the HNSW paper) finds the
    ten nearest points far more often than keeping the nearest ones only."""
    rng = Rng(3)
    unit = lambda v: [x / sqrt(sumprod(v, v)) for x in v]
    centres = [[rng.normal() for _ in range(32)] for _ in range(50)]
    pts = [unit([c + 0.25 * rng.normal() for c in centres[i % 50]]) for i in range(2000)]
    queries = [unit([c + 0.25 * rng.normal() for c in centres[i % 50]]) for i in range(100)]
    recall = {}
    for heuristic in (False, True):
        h = HNSW(M=6, ef_construction=40, heuristic=heuristic)
        for p in pts:
            h.add(p)
        recall[heuristic] = sum(len({i for i, _ in h.exact(q, 10)} & {i for i, _ in h.search(q, 10, 20)})
                                for q in queries) / 1000
    assert recall[True] >= 0.99 and recall[True] > recall[False] + 0.2


def test_passages_for_fixed_questions(eng):
    for q, passage in [('What happened to the lifespan of old mice given rapamycin?', 'c61'),
                       ('How does Raptor help mTORC1 find its substrates?', 'c04')]:
        hits = eng.retrieve(q, eng.link(q), 3)
        assert hits[0].rec.id == passage, '%s -> %s' % (q, [h.rec.id for h in hits])
