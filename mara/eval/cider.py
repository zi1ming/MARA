from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


def _tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def compute_cider(references: list[str], hypotheses: list[str], max_n: int = 4,
                  sigma: float = 6.0) -> float:
    assert len(references) == len(hypotheses)
    refs = [_tokenize(r) for r in references]
    hyps = [_tokenize(h) for h in hypotheses]
                   
    doc_freq = [defaultdict(int) for _ in range(max_n)]
    for r in refs:
        for n in range(max_n):
            for g in set(_ngrams(r, n + 1)):
                doc_freq[n][g] += 1
    n_docs = max(len(refs), 1)

    def tfidf_vec(tokens, n):
        cnt = _ngrams(tokens, n + 1)
        total = sum(cnt.values()) or 1
        vec = {}
        for g, c in cnt.items():
            df = math.log(max(doc_freq[n].get(g, 0), 1))
            vec[g] = (c / total) * (math.log(n_docs) - df)
        return vec

    scores = []
    for r, h in zip(refs, hyps):
        score_n = []
        for n in range(max_n):
            vr, vh = tfidf_vec(r, n), tfidf_vec(h, n)
            num = sum(vh[g] * vr.get(g, 0.0) for g in vh)
            norm_r = math.sqrt(sum(v * v for v in vr.values()))
            norm_h = math.sqrt(sum(v * v for v in vh.values()))
            sim = num / (norm_r * norm_h) if norm_r and norm_h else 0.0
            delta = len(h) - len(r)
            sim *= math.exp(-(delta ** 2) / (2 * sigma ** 2))
            score_n.append(sim)
        scores.append(10.0 * sum(score_n) / max_n)
    return sum(scores) / max(len(scores), 1)
