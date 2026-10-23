"""语料统计 + 质检抽样。

用法：python -I src/corpus/stats.py [--dir data/corpus] [--n 30] [--seed 42]

输出：
  stats.json        条目数、小节分布、三种切块的块数和长度分位数（报告④节、附录 D 直接引用）
  qc_sample.tsv     从 corpus_section 中按固定种子抽 n 块，供人工对照 PDF 核对；
                    填写 ok 列（1 正确 / 0 有误）和 issue 列（错误类型：OCR错字 / 切分错位 / 漏内容 / 其他）
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def quantiles(xs: list[int]) -> dict:
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(len(xs) * p))]
    return {"n": len(xs), "min": xs[0], "p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "max": xs[-1],
            "mean": round(sum(xs) / len(xs), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/corpus")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    d = Path(args.dir)

    load = lambda name: [json.loads(l) for l in (d / name).open(encoding="utf-8")]
    entries = load("entries.jsonl")
    stats = {
        "entries": len(entries),
        "entries_incomplete": [e["drug"] for e in entries if e.get("incomplete")],
        "entries_with_yinpian": sum(any(s["part"] == "饮片" for s in e["sections"]) for e in entries),
        "variants": len({(e["entry_id"], s["variant"]) for e in entries for s in e["sections"] if s["variant"]}),
        "sections": dict(Counter(s["section"] for e in entries for s in e["sections"]).most_common()),
        "chunks": {},
    }
    for name in ("entry", "section", "fixed"):
        chunks = load(f"corpus_{name}.jsonl")
        stats["chunks"][name] = quantiles([len(c["text"]) for c in chunks])
        if name == "section":
            sample = random.Random(args.seed).sample(chunks, args.n)

    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    with (d / "qc_sample.tsv").open("w", encoding="utf-8") as f:
        f.write("chunk_id\tdrug\tpart\tvariant\tsection\tpage\tok\tissue\ttext\n")
        for c in sample:
            text = c["text"].replace("\t", " ").replace("\n", " / ")
            f.write(f"{c['chunk_id']}\t{c['drug']}\t{c['part']}\t{c['variant'] or ''}\t{c['section']}\t"
                    f"{c['page']}\t\t\t{text}\n")

    print(f"条目 {stats['entries']}（含饮片 {stats['entries_with_yinpian']}，炮制品 {stats['variants']}，"
          f"不完整 {stats['entries_incomplete']}）")
    for name, q in stats["chunks"].items():
        print(f"corpus_{name}: {q}")
    print(f"输出 {d / 'stats.json'}、{d / 'qc_sample.tsv'}（{args.n} 块待人工核对）")


if __name__ == "__main__":
    main()
