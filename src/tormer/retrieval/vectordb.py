"""TORmer, step 4: the vector database. Hybrid embeddings, an HNSW index written from scratch,
exhaustive search as the reference, BM25 keyword search and rank fusion.

Run:  python -m tormer.retrieval.vectordb
"""
import heapq
from math import log, sqrt, sumprod

from tormer.knowledge.base import KB, Obj, Rng
from tormer.language.text import norm

STOP = set(('a an the and or but of to in on at by for with from as is are was were be been being it its this that these those there here '
            'what which who whom whose when where why how do does did done can could would should will shall may might must have has had '
            'i you we they he she me my your our their them us not no nor so if then than too very just also about into over under '
            'please tell explain describe say know me any some all both each more most such only own same up down out off again').split(' '))


def fnv(s):
    h = 0x811C9DC5
    for ch in s:
        h = ((h ^ ord(ch)) * 0x01000193) & 0xFFFFFFFF
    return h


def stem(w):
    return w[:6]


# ---------- HNSW (Malkov and Yashunin): a layered graph of near neighbours ----------
class HNSW:
    """Vectors must have unit length; the distance is 1 - dot product. Neighbours are chosen with the paper's heuristic:
    a candidate is linked only if it is closer to the new point than to any neighbour already chosen, which keeps the
    links spread over directions instead of piled up in one cluster."""

    def __init__(self, M=12, ef_construction=80, heuristic=True, seed=12345):
        self.M, self.M0, self.efc, self.mL, self.heuristic = M, 2 * M, ef_construction, 1 / log(M), heuristic
        self.vecs, self.levels, self.links, self.entry, self.top = [], [], [], -1, -1
        self.rng, self.dist_calls = Rng(seed), 0

    def dist(self, q, i):
        self.dist_calls += 1
        return 1 - sumprod(q, self.vecs[i])

    def search_layer(self, q, entry, ef, lc):
        """Best-first search in one layer, starting from the points in entry [(distance, id), ...]."""
        visited = {i for _, i in entry}
        cand = list(entry)                               # nearest first
        best = [(-d, i) for d, i in entry]               # the ef best so far, farthest first
        heapq.heapify(cand)
        heapq.heapify(best)
        while cand:
            d, c = heapq.heappop(cand)
            if d > -best[0][0] and len(best) >= ef:
                break
            for nb in self.links[c][lc]:
                if nb in visited:
                    continue
                visited.add(nb)
                dn = self.dist(q, nb)
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (dn, nb))
                    heapq.heappush(best, (-dn, nb))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def select(self, cands, M):
        """Chooses at most M neighbours from candidates sorted by distance to the base point."""
        if len(cands) <= M or not self.heuristic:
            return cands[:M]
        res, rest = [], []
        for d, c in cands:
            if len(res) >= M:
                break
            (res if all(self.dist(self.vecs[c], r) >= d for _, r in res) else rest).append((d, c))
        return (res + rest)[:M]                          # fill up with the pruned ones

    def add(self, vec):
        i = len(self.vecs)
        level = int(-log(1 - self.rng.rnd()) * self.mL)  # most points live only in layer 0
        self.vecs.append(vec)
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry < 0:
            self.entry, self.top = i, level
            return i
        ep = [(self.dist(vec, self.entry), self.entry)]
        for lc in range(self.top, level, -1):            # walk down through the upper layers
            ep = self.search_layer(vec, ep, 1, lc)[:1]
        for lc in range(min(level, self.top), -1, -1):   # link the point in its own layers
            W = self.search_layer(vec, ep, self.efc, lc)
            nbs = self.select(W, self.M)
            self.links[i][lc] = [j for _, j in nbs]
            for _, j in nbs:
                l = self.links[j][lc]
                l.append(i)
                if len(l) > (self.M0 if lc == 0 else self.M):
                    self.links[j][lc] = [k for _, k in self.select(sorted((self.dist(self.vecs[j], k), k) for k in l), self.M0 if lc == 0 else self.M)]
            ep = W
        if level > self.top:
            self.top, self.entry = level, i
        return i

    def search(self, q, k, ef=48):
        if self.entry < 0:
            return []
        ep = [(self.dist(q, self.entry), self.entry)]
        for lc in range(self.top, 0, -1):
            ep = self.search_layer(q, ep, 1, lc)[:1]
        return [(i, 1 - d) for d, i in self.search_layer(q, ep, max(ef, k), 0)[:k]]

    def exact(self, q, k):
        """Exhaustive search: compares the query with every vector. The reference for the index."""
        return sorted(((i, sumprod(q, v)) for i, v in enumerate(self.vecs)), key=lambda t: -t[1])[:k]


# ---------- hybrid embeddings ----------
class Embedder:
    """block 1: hashed character n-grams of the words (robust to inflection and typos),
    block 2: the entities recognised in the text,
    block 3: weighted mean of token embeddings from the project's own transformer (when a tokenizer and a model are given)."""

    def __init__(self, lex, tok=None, model=None, lex_dim=320, ent_dim=64, weights=(1.0, 0.9, 0.5)):
        self.lex, self.tok, self.model, self.dl, self.de = lex, tok, model, lex_dim, ent_dim
        self.ds = model.D if model else 0
        self.w, self.dim, self.idf, self.idf_default = weights, lex_dim + ent_dim + self.ds, {}, 1.0

    def terms(self, text, query=False):
        words, ents = [], []
        for kind, v, _, _ in self.lex.segment(text, query):
            if kind == 'ent':
                ents.append(v)
            elif kind in ('word', 'site') and len(v) > 1 and norm(v) not in STOP:
                words.append(norm(v))
        return words, ents

    def keys(self, text, query=False):
        words, ents = self.terms(text, query)
        return [stem(w) for w in words] + ['E:' + e for e in ents]

    def fit(self, texts):
        """IDF statistics of the collection: rare words and entities weigh more."""
        df = {}
        for t in texts:
            for k in dict.fromkeys(self.keys(t)):
                df[k] = df.get(k, 0) + 1
        self.idf = {k: log(1 + (len(texts) - c + 0.5) / (c + 0.5)) for k, c in df.items()}
        self.idf_default = log(1 + (len(texts) + 0.5) / 0.5)

    def embed(self, text, query=False):
        words, ents = self.terms(text, query)
        v, dl, de = [0.0] * self.dim, self.dl, self.de
        for w in words:
            p = '^' + w + '$'
            grams = [p[i:i + n] for n in (3, 4, 5) for i in range(len(p) - n + 1)]
            wt = self.idf.get(stem(w), self.idf_default) / sqrt(len(grams) or 1)
            for g in grams:
                h = fnv(g)
                v[h % dl] += -wt if h & 0x80000000 else wt
        for e in ents:
            wt = self.idf.get('E:' + e, self.idf_default)
            v[dl + fnv('E:' + e) % de] += wt
            v[dl + fnv('e2:' + e) % de] += 0.5 * wt
        if self.ds:
            for i in self.tok.encode(text, query):
                if i >= self.tok.n_special:
                    wt = 2 if self.tok.is_ent(i) else 1
                    for j, x in enumerate(self.model.P['wte'][i]):
                        v[dl + de + j] += wt * x
        for a, b, wt in ((0, dl, self.w[0]), (dl, dl + de, self.w[1]), (dl + de, self.dim, self.w[2])):
            s = sqrt(sumprod(v[a:b], v[a:b]))            # every block gets its own length ...
            if s > 0:
                v[a:b] = [x * wt / s for x in v[a:b]]
        s = sqrt(sumprod(v, v)) or 1.0                   # ... and the whole vector unit length
        return [x / s for x in v]


# ---------- BM25: classic keyword ranking ----------
class BM25:
    def __init__(self, emb, k1=1.4, b=0.6):
        self.emb, self.k1, self.b, self.lengths, self.inv = emb, k1, b, [], {}

    def add(self, text):
        ts, tf = self.emb.keys(text), {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        for t, c in tf.items():
            self.inv.setdefault(t, []).append((len(self.lengths), c))
        self.lengths.append(len(ts))

    def search(self, q, k):
        sc, N, avg = {}, len(self.lengths), sum(self.lengths) / len(self.lengths)
        for t in dict.fromkeys(self.emb.keys(q, True)):
            posting = self.inv.get(t)
            if posting:
                idf = log(1 + (N - len(posting) + 0.5) / (len(posting) + 0.5))
                for d, tf in posting:
                    sc[d] = sc.get(d, 0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[d] / avg))
        return sorted(sc.items(), key=lambda t: -t[1])[:k]


# ---------- the database: records with metadata + vector index + BM25 ----------
class VectorDB:
    def __init__(self, emb, M=12, ef_construction=80):
        self.emb, self.hnsw, self.bm, self.recs = emb, HNSW(M, ef_construction), BM25(emb), []
        self.learned = None                              # the trained search of retriever.py (step 16), when there is one

    def add(self, rec):
        """rec.text is shown and given to the model; rec.itext (optional) is what gets indexed."""
        t = rec.itext or rec.text
        self.hnsw.add(self.emb.embed(t))
        self.bm.add(t)
        self.recs.append(rec)

    def search(self, query, k=5, exact=False, ef=64, vector_only=False):
        """Hybrid search: vectors (HNSW or exhaustive) + BM25 (+ the trained search, when there is one), merged by
        reciprocal rank fusion. With three rankings the sum is scaled by 2/3, so that it stays as large as it was with
        two and the engine's small bonuses keep their weight."""
        qv, pool = self.emb.embed(query, True), max(4 * k, 24)
        lists = [('vec', self.hnsw.exact(qv, pool) if exact else self.hnsw.search(qv, pool, ef)),
                 ('bm25', [] if vector_only else self.bm.search(query, pool))]
        if self.learned and not vector_only:
            lists.append(('learned', self.learned.search(query, pool)))
        scale, fused = 2 / len(lists), {}
        for key, hits in lists:
            for rank, (i, score) in enumerate(hits):
                o = fused.setdefault(i, Obj(i=i, rec=self.recs[i], rrf=0.0, vec=0.0, bm25=0.0, learned=0.0))
                o.rrf += scale / (60 + rank)
                o[key] = score
        return sorted(fused.values(), key=lambda o: -o.rrf)[:k]


def card_text(e):
    return (e.l[0].upper() + e.l[1:] if e.c else e.l) + ': ' + e.d


def records(kb=KB):
    """The retrieval units: the passages and one card per entity."""
    recs = [Obj(kind='chunk', id=c.id, text=c.t, sec=c.sec, refs=c.refs) for c in kb.chunks]
    recs += [Obj(kind='card', id='card:' + e.id, ent=e.id, text=card_text(e), itext=card_text(e) + ' ' + e.k[0].upper() + e.k[1:] + '.',
                 sec='Entity card', refs=[]) for e in kb.entities]
    return recs


if __name__ == '__main__':
    import time

    from tormer.language.text import Lexicon
    emb, recs = Embedder(Lexicon(KB)), records()
    emb.fit([r.itext or r.text for r in recs])
    db = VectorDB(emb)
    t0 = time.time()
    for r in recs:
        db.add(r)
    print('database: %d records, %d dimensions, built in %.1f s; layers %d, links %d'
          % (len(recs), emb.dim, time.time() - t0, db.hnsw.top + 1, sum(len(l) for ls in db.hnsw.links for l in ls)))
    for q in ('How do amino acids reach mTORC1 at the lysosome?', 'side effects of rapamycin on insulin sensitivity'):
        print('\n' + q)
        for o in db.search(q, 3):
            print('   rrf %.4f  vec %.2f  bm25 %5.2f  [%s] %s' % (o.rrf, o.vec, o.bm25, o.rec.id, o.rec.text[:70]))
    # how often does the index find what the exhaustive search finds?
    same = total = 0
    for r in recs[::2]:
        qv = emb.embed(r.text[:60], True)
        ex = {i for i, _ in db.hnsw.exact(qv, 5)}
        same += len(ex & {i for i, _ in db.hnsw.search(qv, 5, 64)})
        total += len(ex)
    print('\nHNSW against exhaustive search on the database: %d of %d neighbours found' % (same, total))
    # the same test on harder data: 2000 points in 50 tight clusters, with and without the neighbour heuristic
    rng = Rng(3)
    unit = lambda v: [x / sqrt(sumprod(v, v)) for x in v]
    centres = [[rng.normal() for _ in range(32)] for _ in range(50)]
    pts = [unit([c + 0.25 * rng.normal() for c in centres[i % 50]]) for i in range(2000)]
    queries = [unit([c + 0.25 * rng.normal() for c in centres[i % 50]]) for i in range(100)]
    for heuristic in (False, True):
        h, t0 = HNSW(M=6, ef_construction=40, heuristic=heuristic), time.time()
        for p in pts:
            h.add(p)
        hit = sum(len({i for i, _ in h.exact(q, 10)} & {i for i, _ in h.search(q, 10, 20)}) for q in queries)
        print('clustered points, %s: recall %.1f%%  (built in %.0f s)' % ('with the heuristic   ' if heuristic else 'nearest neighbours only', hit / 10, time.time() - t0))
