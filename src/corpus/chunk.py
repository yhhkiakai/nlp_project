"""三种切块策略 + 药名词典。

用法：python -I src/corpus/chunk.py [--entries data/corpus/entries.jsonl] [--out-dir data/corpus]
        [--size 300] [--overlap 50]

输出：
  corpus_entry.jsonl    按条目：一个条目一块
  corpus_section.jsonl  按【】小节：一个（部分, 炮制品, 小节）一块
  corpus_fixed.jsonl    固定长度：条目内按 --size 字切，相邻块重叠 --overlap 字，不跨条目
  drug_dict.txt         jieba 用户词典（药名、别名、炮制品名），每行"词 词频 词性"
  drugs.tsv             药名表：药名、别名、拼音、拉丁名、炮制品、PDF 页

chunk 格式见 docs/分工.md。每块 text 开头带"药名（部分/炮制品）【小节】"前缀，
否则"置阴凉干燥处，防潮。"这样的小节正文里没有药名，检索时无从匹配。
"""
import argparse
import bisect
import json
import re
from pathlib import Path

# "【鉴别】(除横切面外)【检查】【含量测定】同药材。"：饮片只是引用药材的内容，本身没有正文
REF_ONLY_RE = re.compile(r"^【.+同.{1,8}。?$")


def label(entry: dict, sec: dict) -> str:
    """块前缀里的位置说明：药材部分只写药名，饮片写炮制品名或"饮片"。"""
    if sec["part"] == "药材":
        return entry["drug"]
    return f"{entry['drug']}（{sec['variant'] or '饮片'}）"


def section_text(entry: dict, sec: dict) -> str:
    return f"{label(entry, sec)}【{sec['section']}】{sec['text']}"


def entry_lines(entry: dict) -> list[tuple[str, int]]:
    """整条目的正文行及其 PDF 页：按原顺序拼接各小节，引用句只保留一次。"""
    lines, seen_ref, last = [], set(), None
    for sec in entry["sections"]:
        where = (sec["part"], sec["variant"])
        if where != last:
            if sec["part"] == "饮片":
                lines.append((f"〔{sec['variant'] or '饮片'}〕", sec["page"]))
            last = where
        if REF_ONLY_RE.match(sec["text"]):
            if (where, sec["text"]) not in seen_ref:
                seen_ref.add((where, sec["text"]))
                lines.append((sec["text"], sec["page"]))
            continue
        text = sec["text"] if sec["section"] == "来源" else f"【{sec['section']}】{sec['text']}"
        lines.append((text, sec["page"]))
    return lines


def entry_body(entry: dict) -> str:
    return "\n".join(t for t, _ in entry_lines(entry))


def base(entry: dict, strategy: str, idx: int) -> dict:
    return {"chunk_id": f"{strategy}-{entry['entry_id']:04d}-{idx:03d}", "drug": entry["drug"],
            "pinyin": entry["pinyin"], "latin": entry["latin"]}


def chunk_entry(entry: dict) -> list[dict]:
    return [{**base(entry, "entry", 0), "part": None, "variant": None, "section": None,
             "page": entry["page"], "text": f"{entry['drug']}\n{entry_body(entry)}"}]


def chunk_section(entry: dict) -> list[dict]:
    out = []
    for sec in entry["sections"]:
        if REF_ONLY_RE.match(sec["text"]):
            continue  # 内容在药材部分对应小节里，单独成块只会产生大量重复的"同药材"
        out.append({**base(entry, "section", len(out)), "part": sec["part"], "variant": sec["variant"],
                    "section": sec["section"], "page": sec["page"], "text": section_text(entry, sec)})
    return out


def chunk_fixed(entry: dict, size: int, overlap: int) -> list[dict]:
    lines = entry_lines(entry)
    body = "\n".join(t for t, _ in lines)
    # 每行在 body 中的起始偏移，用来给块标页码（取块起点所在行的页）
    offsets, pos = [], 0
    for text, _ in lines:
        offsets.append(pos)
        pos += len(text) + 1
    out, start, step = [], 0, size - overlap
    while start < len(body):
        piece = body[start:start + size]
        k = bisect.bisect_right(offsets, start) - 1
        out.append({**base(entry, "fixed", len(out)), "part": None, "variant": None, "section": None,
                    "page": lines[k][1], "text": f"{entry['drug']}\n{piece}"})
        if start + size >= len(body):
            break
        start += step
    return out


def write_dict(entries: list[dict], out_dir: Path) -> int:
    """jieba 用户词典 + 药名表。词频给高一些，保证药名作为整词切出。"""
    words: dict[str, str] = {}
    rows = []
    for e in entries:
        if not e["drug"]:
            continue
        variants = sorted({s["variant"] for s in e["sections"] if s["variant"]})
        for w in [e["drug"], *e["aliases"], *variants]:
            words.setdefault(w, "nz")
        rows.append("\t".join([e["drug"], "|".join(e["aliases"]), e["pinyin"], e["latin"],
                               "|".join(variants), str(e["page"])]))
    with (out_dir / "drug_dict.txt").open("w", encoding="utf-8") as f:
        for w in sorted(words, key=lambda w: (-len(w), w)):
            f.write(f"{w} 100000 {words[w]}\n")
    with (out_dir / "drugs.tsv").open("w", encoding="utf-8") as f:
        f.write("drug\taliases\tpinyin\tlatin\tvariants\tpage\n")
        f.write("\n".join(rows) + "\n")
    return len(words)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="data/corpus/entries.jsonl")
    ap.add_argument("--out-dir", default="data/corpus")
    ap.add_argument("--size", type=int, default=300, help="固定长度切块的块长（字）")
    ap.add_argument("--overlap", type=int, default=50, help="固定长度切块的重叠（字）")
    args = ap.parse_args()

    with open(args.entries, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    strategies = {
        "entry": chunk_entry,
        "section": chunk_section,
        "fixed": lambda e: chunk_fixed(e, args.size, args.overlap),
    }
    for name, fn in strategies.items():
        chunks = [c for e in entries for c in fn(e)]
        lens = sorted(len(c["text"]) for c in chunks)
        with (out_dir / f"corpus_{name}.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"corpus_{name}.jsonl：{len(chunks)} 块，长度 中位数 {lens[len(lens) // 2]}，"
              f"P90 {lens[int(len(lens) * 0.9)]}，最长 {lens[-1]}")
    n_words = write_dict(entries, out_dir)
    print(f"drug_dict.txt：{n_words} 词；输出目录 {out_dir}")


if __name__ == "__main__":
    main()
