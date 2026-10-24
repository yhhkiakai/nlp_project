"""非大模型基线一键入口：5 个检索器 × 3 种切块的检索结果 + 规则问答的答案。

用法：python -I src/baseline/run.py [--queries data/eval/dev.jsonl] [--corpus-dir data/corpus]
        [--out-dir outputs] [--k 10] [--min-score 8.0]

检索器：bm25-jieba、bm25-jieba-dict、bm25-bigram、w2v-avg、w2v-idf（词向量平均 / idf 加权平均，
        jieba-dict 分词，在 corpus_section 上训练）
输出（格式见 docs/分工.md 的"数据格式"）：
  outputs/retrieval_{检索器}_{切块}.jsonl   每题前 k 个结果
  outputs/answers_rule.jsonl               规则问答；比格式多一个 reason 字段，记录走了哪条规则
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

import analyzers  # noqa: E402
import w2v  # noqa: E402
from bm25 import BM25  # noqa: E402
from rule_qa import RuleQA  # noqa: E402

CORPORA = ("entry", "section", "fixed")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="data/eval/dev.jsonl")
    ap.add_argument("--corpus-dir", default="data/corpus")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-score", type=float, default=8.0, help="规则问答兜底检索的拒答阈值")
    args = ap.parse_args()

    queries_path = Path(args.queries)
    if not queries_path.exists():
        sys.exit(f"找不到评测题 {queries_path}。评测集到位前可先用 src/baseline/selfcheck.py gen 生成自检题，"
                 f"再加 --queries data/tmp/selfcheck.jsonl")
    queries = load_jsonl(queries_path)
    corpus_dir, out_dir = Path(args.corpus_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drug_dict = str(corpus_dir / "drug_dict.txt")
    print(f"评测题 {len(queries)} 道（{queries_path}），每题取前 {args.k} 个结果")

    t0 = time.perf_counter()
    wv = w2v.train(str(corpus_dir / "corpus_section.jsonl"))
    print(f"word2vec 训练完成：词表 {len(wv)} 词，{time.perf_counter() - t0:.1f}s")

    for corpus in CORPORA:
        chunks = load_jsonl(corpus_dir / f"corpus_{corpus}.jsonl")
        ids = [c["chunk_id"] for c in chunks]
        for name in analyzers.NAMES:
            t = time.perf_counter()
            tokenize = analyzers.get(name, drug_dict)
            docs = [tokenize(c["text"]) for c in chunks]
            retrievers = {f"bm25-{name}": BM25(docs)}
            if name == "jieba-dict":
                retrievers["w2v-avg"] = w2v.W2VRetriever(wv, docs)
                retrievers["w2v-idf"] = w2v.W2VRetriever(wv, docs, idf=True)
            for rname, r in retrievers.items():
                rows = []
                for q in queries:
                    hits = r.search(tokenize(q["question"]), args.k)
                    rows.append({"qid": q["qid"], "retriever": rname, "corpus": corpus,
                                 "hits": [{"chunk_id": ids[i], "score": round(s, 4), "rank": n + 1}
                                          for n, (i, s) in enumerate(hits)]})
                write_jsonl(out_dir / f"retrieval_{rname}_{corpus}.jsonl", rows)
            print(f"{corpus:<8}{name:<11}{len(chunks)} 块，{time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    qa = RuleQA(load_jsonl(corpus_dir / "corpus_section.jsonl"), str(corpus_dir / "drugs.tsv"), args.min_score,
                drug_dict)
    rows = []
    for q in queries:
        start = time.perf_counter()
        r = qa.answer(q["question"])
        rows.append({"qid": q["qid"], "system": "rule", "answer": r["answer"], "refused": r["refused"],
                     "citations": r["citations"], "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                     "tokens": None, "reason": r["reason"]})
    write_jsonl(out_dir / "answers_rule.jsonl", rows)
    n_refused = sum(r["refused"] for r in rows)
    print(f"规则问答：{len(rows)} 题，拒答 {n_refused} 题，{time.perf_counter() - t:.1f}s")
    print(f"全部完成，用时 {time.perf_counter() - t0:.1f}s，输出在 {out_dir}/")


if __name__ == "__main__":
    main()
