"""开发期自检：评测集到位前，用模板题检查基线有没有跑对。这里的数字只用于调试，不进报告。

用法：
  python -I src/baseline/selfcheck.py gen   [--n 200] [--seed 42] [--out data/tmp/selfcheck.jsonl]
  python -I src/baseline/selfcheck.py eval  [--queries data/tmp/selfcheck.jsonl] [--out-dir outputs]
  python -I src/baseline/selfcheck.py split                # 药名被默认 jieba 切开的情况

gen   从 corpus_section 按固定种子抽 (药名, 小节)，生成两类模板题，格式同 data/eval（含 evidence）：
        exact  "{正名}的{小节}是什么"
        alias  "{别名/拼音/拉丁名}的{小节}是什么"
eval  按 docs/分工.md 的"指标口径"算每个检索文件的 Recall@k、MRR，以及规则问答的命中率。
      最终数字以方面三的评测脚本为准，这里的实现可供对照
split 统计药名在两种 jieba 下是否被切成一个整词（原理点 1 的佐证）
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

import analyzers  # noqa: E402
from run import CORPORA, load_jsonl, write_jsonl  # noqa: E402

KS = (1, 3, 5, 10)
PREFIX_RE = re.compile(r"^[^【]*【[^】]+】")
SENT_END_RE = re.compile(r"(?<=[。；])")
WS_RE = re.compile(r"\s+")


def evidence_of(text: str) -> str:
    """取小节正文开头的句子，凑够 15 字（全文不足 15 字就取全文）。"""
    body, out = PREFIX_RE.sub("", text), ""
    for sent in SENT_END_RE.split(body):
        out += sent
        if len(out) >= 15:
            break
    return out


def gen(args) -> None:
    chunks = load_jsonl(Path(args.corpus_dir) / "corpus_section.jsonl")
    with open(Path(args.corpus_dir) / "drugs.tsv", encoding="utf-8") as f:
        other_names = {r["drug"]: [*filter(None, r["aliases"].split("|")), r["pinyin"], r["latin"]]
                       for r in csv.DictReader(f, delimiter="\t")}
    # 每个 (药名, 小节) 只取一块，优先药材部分；跳过药材和饮片同名小节内容不同、问题里又区分不了的情况
    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in chunks:
        pairs[(c["drug"], c["section"])].append(c)
    usable = [(k, v[0]) for k, v in pairs.items()
              if len({PREFIX_RE.sub("", c["text"]) for c in v}) == 1 and k[0] != "山豆根"]
    rng = random.Random(args.seed)
    rows = []
    for n, ((drug, section), c) in enumerate(rng.sample(usable, args.n)):
        alias = n % 3 == 2  # 三分之一用别名、拼音或拉丁名问
        name = rng.choice(other_names[drug]) if alias else drug
        evidence = evidence_of(c["text"])
        rows.append({"qid": f"s{n + 1:03d}", "type": "alias" if alias else "exact",
                     "question": f"{name}的{section}是什么",
                     "gold": [{"drug": drug, "section": section, "evidence": evidence}],
                     "answer": PREFIX_RE.sub("", c["text"])})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    print(f"生成 {len(rows)} 道自检题（从 {len(usable)} 个可用的 药名+小节 中抽取）→ {out}")


def is_hit(chunk: dict, gold: dict) -> bool:
    """docs/分工.md 的命中判定：小节切块比 药名+小节；条目和固定长度切块比 药名 + evidence 前 15 字。"""
    if chunk["drug"] != gold["drug"]:
        return False
    if chunk["section"] is not None:
        return chunk["section"] == gold["section"]
    return WS_RE.sub("", gold["evidence"])[:15] in WS_RE.sub("", chunk["text"])


def retrieval_metrics(queries: list[dict], results: dict[str, dict], chunks: dict[str, dict]) -> dict:
    recall = {k: 0.0 for k in KS}
    mrr = 0.0
    qs = [q for q in queries if q["gold"]]
    for q in qs:
        hits = [chunks[h["chunk_id"]] for h in results[q["qid"]]["hits"]]
        for k in KS:
            recall[k] += sum(any(is_hit(c, g) for c in hits[:k]) for g in q["gold"]) / len(q["gold"])
        first = next((n for n, c in enumerate(hits) if any(is_hit(c, g) for g in q["gold"])), None)
        mrr += 0 if first is None else 1 / (first + 1)
    return {**{f"R@{k}": recall[k] / len(qs) for k in KS}, "MRR": mrr / len(qs)}


def evaluate(args) -> None:
    queries = load_jsonl(Path(args.queries))
    out_dir = Path(args.out_dir)
    by_type = defaultdict(list)
    for q in queries:
        by_type[q["type"]].append(q)
    groups = {"all": queries, **by_type}
    print(f"{'检索器':<16}{'切块':<9}{'题型':<8}" + "".join(f"{m:>7}" for m in [*(f'R@{k}' for k in KS), "MRR"]))
    for corpus in CORPORA:
        chunks = {c["chunk_id"]: c for c in load_jsonl(Path(args.corpus_dir) / f"corpus_{corpus}.jsonl")}
        for path in sorted(out_dir.glob(f"retrieval_*_{corpus}.jsonl")):
            results = {r["qid"]: r for r in load_jsonl(path)}
            retriever = path.stem[len("retrieval_"):-len(corpus) - 1]
            for g, qs in groups.items():
                m = retrieval_metrics(qs, results, chunks)
                print(f"{retriever:<16}{corpus:<9}{g:<8}" + "".join(f"{v:>7.3f}" for v in m.values()))

    section_chunks = {c["chunk_id"]: c for c in load_jsonl(Path(args.corpus_dir) / "corpus_section.jsonl")}
    answers = {r["qid"]: r for r in load_jsonl(out_dir / "answers_rule.jsonl")}
    for g, qs in groups.items():
        qs = [q for q in qs if q["gold"]]
        hit = sum(any(is_hit(section_chunks[c], gd) for c in answers[q["qid"]]["citations"] for gd in q["gold"])
                  for q in qs)
        refused = sum(answers[q["qid"]]["refused"] for q in qs)
        print(f"规则问答 {g:<8}引用命中 {hit}/{len(qs)} = {hit / len(qs):.3f}，误拒 {refused}")
    misses = [q for q in queries if q["gold"] and not any(
        is_hit(section_chunks[c], gd) for c in answers[q["qid"]]["citations"] for gd in q["gold"])]
    for q in misses[:args.show]:
        a = answers[q["qid"]]
        print(f"  未命中 {q['qid']} {q['question']} → {a['citations']}；{a['reason']}")


def split_stats(args) -> None:
    with open(Path(args.corpus_dir) / "drugs.tsv", encoding="utf-8") as f:
        drugs = [r["drug"] for r in csv.DictReader(f, delimiter="\t")]
    drug_dict = str(Path(args.corpus_dir) / "drug_dict.txt")
    for name in ("jieba", "jieba-dict"):
        tokenize = analyzers.get(name, drug_dict)
        split = [(d, tokenize(d)) for d in drugs if tokenize(d) != [d]]
        print(f"{name}：{len(drugs)} 个正名里有 {len(split)} 个没被切成整词，例如 "
              + "、".join(f"{d}→{'/'.join(t)}" for d, t in split[:8]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "eval", "split"])
    ap.add_argument("--corpus-dir", default=str(analyzers.ROOT / "data/corpus"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(analyzers.ROOT / "data/tmp/selfcheck.jsonl"))
    ap.add_argument("--queries", default=str(analyzers.ROOT / "data/tmp/selfcheck.jsonl"))
    ap.add_argument("--out-dir", default=str(analyzers.ROOT / "outputs"))
    ap.add_argument("--show", type=int, default=10, help="eval 时列出多少个规则问答未命中的题")
    args = ap.parse_args()
    {"gen": gen, "eval": evaluate, "split": split_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
