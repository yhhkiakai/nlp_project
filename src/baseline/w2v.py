"""词向量平均检索：在本语料上训练 word2vec，文档和查询都取词向量均值（或 idf 加权均值），按余弦相似度排序。

用法（单独训练并查看近义词）：python -I src/baseline/w2v.py [--corpus data/corpus/corpus_section.jsonl]
        [--out data/models/w2v.kv] [--probe 人参 贮藏 功能与主治]

训练语料：corpus_section 全文按"。"和换行切句，用 jieba-dict 分词。用按小节的切块，是因为每块开头都有
"药名【小节】"，药名和小节名才会和正文一起出现；按条目的全文里药名大多只在标题出现一次，
"来源"小节也没有【来源】标签，这些词会因出现次数不够进不了词表。
单线程 + 固定种子 + 确定性哈希，同一份语料重复训练得到完全相同的向量。
gensim 默认用内置 hash() 给每个词的初始向量取种子，而 Python 对字符串的 hash 每次启动都随机，
只固定 seed 复现不了，所以换成 crc32。
"""
import argparse
import json
import math
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

import numpy as np  # noqa: E402
from gensim.models import KeyedVectors, Word2Vec  # noqa: E402

import analyzers  # noqa: E402

PARAMS = {"vector_size": 100, "window": 5, "min_count": 2, "sg": 1, "epochs": 20, "seed": 42, "workers": 1}
SENT_RE = re.compile(r"[。\n]")


def stable_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def sentences(corpus: str, tokenize) -> list[list[str]]:
    out = []
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            for sent in SENT_RE.split(json.loads(line)["text"]):
                tokens = tokenize(sent)
                if len(tokens) >= 2:
                    out.append(tokens)
    return out


def train(corpus: str, out: str | None = None) -> KeyedVectors:
    """训练并返回词向量；out 不为空时把词向量存下来（只存词向量，不存训练状态）。"""
    model = Word2Vec(sentences(corpus, analyzers.get("jieba-dict")), hashfxn=stable_hash, **PARAMS)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        model.wv.save(out)
    return model.wv


class W2VRetriever:
    """文档向量 = 词向量均值（只算词表内的词），再做 L2 归一化。

    idf=True 时按 idf 加权平均：idf(t) = ln(N / (df + 1)) + 1，df 在检索的这份切块上统计，
    没在切块里出现过的词按 df=0 算。"的""本品"这类高频词权重低，药名这类低频词权重高。
    """

    def __init__(self, wv, docs: list[list[str]], idf: bool = False):
        self.wv = wv
        self.idf = None
        if idf:
            n = len(docs)
            df = Counter(t for d in docs for t in set(d))
            self.idf = {t: math.log(n / (c + 1)) + 1 for t, c in df.items()}
            self.default_idf = math.log(n) + 1
        self.matrix = np.stack([self.embed(d) for d in docs])

    def embed(self, tokens: list[str]) -> np.ndarray:
        tokens = [t for t in tokens if t in self.wv.key_to_index]
        if not tokens:
            return np.zeros(self.wv.vector_size, dtype=np.float32)
        vecs = np.stack([self.wv[t] for t in tokens])
        if self.idf is None:
            v = vecs.mean(axis=0)
        else:
            w = np.array([self.idf.get(t, self.default_idf) for t in tokens])
            v = w @ vecs / w.sum()
        return v / (np.linalg.norm(v) or 1.0)

    def search(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """返回前 k 个 (文档下标, 余弦相似度)；查询里的词全不在词表中时返回空列表。"""
        q = self.embed(query)
        if not q.any():
            return []
        s = self.matrix @ q
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/corpus_section.jsonl")
    ap.add_argument("--out", default="data/models/w2v.kv")
    ap.add_argument("--probe", nargs="*", default=["人参", "贮藏", "功能与主治", "孕妇"],
                    help="训练完打印这些词的近义词，用来粗看向量质量")
    args = ap.parse_args()

    wv = train(args.corpus, args.out)
    print(f"词表 {len(wv)} 词，向量 {wv.vector_size} 维；词向量存到 {args.out}")
    for w in args.probe:
        if w in wv.key_to_index:
            near = "、".join(f"{t}({s:.2f})" for t, s in wv.most_similar(w, topn=8))
            print(f"{w}：{near}")
        else:
            print(f"{w}：不在词表中")


if __name__ == "__main__":
    main()
