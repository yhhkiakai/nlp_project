"""BM25 检索（Okapi BM25，倒排表 + numpy）。

score(q, d) = Σ_{t∈q} idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t) = ln((N − df + 0.5) / (df + 0.5) + 1)   （Lucene 的写法，保证 idf 非负）

查询里重复出现的词只算一次。
"""
import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        dl = np.array([len(d) for d in docs], dtype=np.float64)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                postings[term].append((i, tf))
        # 每个词的 (文档下标数组, 词频数组, idf)
        self.index = {}
        for term, plist in postings.items():
            ids = np.array([i for i, _ in plist], dtype=np.int64)
            tfs = np.array([tf for _, tf in plist], dtype=np.float64)
            idf = math.log((self.n - len(plist) + 0.5) / (len(plist) + 0.5) + 1)
            self.index[term] = (ids, tfs, idf)
        self.k1 = k1
        self.norm = k1 * (1 - b + b * dl / max(dl.mean(), 1e-9))  # 每篇文档的长度归一项

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for term in dict.fromkeys(query):
            if term in self.index:
                ids, tfs, idf = self.index[term]
                s[ids] += idf * tfs * (self.k1 + 1) / (tfs + self.norm[ids])
        return s

    def search(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """返回前 k 个 (文档下标, 分数)，只含分数大于 0 的；同分按文档顺序。"""
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]
