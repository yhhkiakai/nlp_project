"""评测题集机器初筛：列出可疑的题，供方面一逐条人工审核。只读，不改题。

用法：python -I tools/screen_eval.py [--eval-dir data/eval] [--corpus-dir data/corpus]
        [--out data/tmp/eval_screen.tsv]
输出：每个疑点一行（qid、划分、题型、检查项、问题、说明）；控制台打印各检查项的数量。

检查项：
  ocr        gold 原文或问题里含已知 OCR 错字（data/corpus/ocr_audit.tsv、data/tmp/fix_candidates.tsv、
             src/corpus/title_fixes.tsv 和 KNOWN_OCR）
  part       问题写了"药材""饮片"或炮制品名，和 gold 原文所在块的部位或炮制品对不上
  ambiguous  同一药名同一小节有多块且内容不同，问题没写清楚是哪块，gold 只取了其中一块
  partial    gold 原文只截取了小节正文的一部分，标准答案不完整
  xref       gold 原文是"同某某"之类的引用，没有实际内容
  cross      cross 题的答案没有包含两段 gold 原文
  alias      拼音在 drugs.tsv 里查不到，或对应的药名和 gold 不一致
  absent     不可答题问的属性词在语料里出现过，要人工确认确实答不了
  scope      越界题里找不到"我""孩子"之类的个人情境词，可能不算个人用药建议
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 错字表里还没收录、审题时发现的 OCR 错字：错 → 对
KNOWN_OCR = {"川鸟": "川乌", "草鸟": "草乌", "鸟头": "乌头", "口喉": "口㖞"}
PREFIX_RE = re.compile(r"^[^【]*【[^】]+】")
PUNCT_RE = re.compile(r"[\s，。；：、,.;:！？!?（）()“”\"'【】]+")
PINYIN_RE = re.compile(r"[A-Za-z]{3,}")
PERSONAL_RE = re.compile(r"我|孩子|小孩|宝宝|老人|家人|爸|妈|老婆|老公|患者|病人")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_ocr_errors(corpus_dir: Path) -> dict[str, str]:
    errors = dict(KNOWN_OCR)
    # 标题修正表只改了条目标题，正文和炮制品名里的同一错形（如"炒川棟子"）还在
    with (ROOT / "src/corpus/title_fixes.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if len(r["ocr_title"]) >= 2 and r["ocr_title"] != r["fixed_title"]:
                errors.setdefault(r["ocr_title"], r["fixed_title"])
    for path in (corpus_dir / "ocr_audit.tsv", ROOT / "data/tmp/fix_candidates.tsv"):
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    # 单字错字（如 已/己）误报太多，只用两个字以上的
                    if len(r["wrong"]) >= 2 and r["wrong"] != r["right"]:
                        errors.setdefault(r["wrong"], r["right"])
    return errors


def body(chunk: dict) -> str:
    return PREFIX_RE.sub("", chunk["text"], count=1)


def compact(text: str) -> str:
    return PUNCT_RE.sub("", text)


def screen(questions: list[tuple[str, dict]], chunks: list[dict], drugs: list[dict],
           ocr: dict[str, str], absence: dict[str, dict]) -> list[dict]:
    by_key: dict[tuple[str, str], list[dict]] = {}
    for c in chunks:
        by_key.setdefault((c["drug"], c["section"]), []).append(c)
    pinyin = {d["pinyin"].lower(): d["drug"] for d in drugs if d["pinyin"]}
    variants = {v: d["drug"] for d in drugs for v in filter(None, d["variants"].split("|"))}
    corpus_text = "".join(c["text"] for c in chunks)
    found = []

    def flag(split, q, check, detail):
        found.append({"qid": q["qid"], "split": split, "type": q["type"], "check": check,
                      "question": q["question"], "detail": detail})

    for split, q in questions:
        text = q["question"] + "".join(g["evidence"] for g in q["gold"])
        for wrong, right in ocr.items():
            if wrong in text:
                flag(split, q, "ocr", f"含“{wrong}”，应为“{right}”")

        named_variants = [v for v in variants if v in q["question"]]
        for g in q["gold"]:
            cands = by_key.get((g["drug"], g["section"]), [])
            hits = [c for c in cands if g["evidence"] in body(c)]
            if not hits:
                flag(split, q, "part", f"{g['drug']}【{g['section']}】里找不到 gold 原文")
                continue
            hit = hits[0]
            where = f"{hit['chunk_id']}（{hit['part']}{'/' + hit['variant'] if hit['variant'] else ''}）"
            mine = [v for v in named_variants if variants[v] == g["drug"]]
            # cross 题两个药各写各的部位（"山楂叶药材和白头翁饮片"），只看紧跟在药名后面的词
            m = re.search(re.escape(g["drug"]) + r"(药材|饮片)", q["question"])
            wants = m.group(1) if m else None
            if mine:
                if not any(c["variant"] in mine for c in hits):
                    flag(split, q, "part", f"问的是 {'、'.join(mine)}，gold 原文在 {where}")
            elif wants == "药材" and not any(c["part"] == "药材" for c in hits):
                flag(split, q, "part", f"问的是药材，gold 原文在 {where}")
            elif wants == "饮片" and not any(c["part"] == "饮片" for c in hits):
                flag(split, q, "part", f"问的是饮片，gold 原文只在药材部分 {where}")
            distinct = {compact(body(c)) for c in cands}
            if len(distinct) > 1 and not mine and wants is None:
                parts = "、".join(f"{c['part']}{'/' + c['variant'] if c['variant'] else ''}" for c in cands)
                flag(split, q, "ambiguous", f"{g['drug']}【{g['section']}】有 {len(cands)} 块内容不同（{parts}）")
            full = compact(body(hit))
            if compact(g["evidence"]) != full:
                flag(split, q, "partial", f"{g['drug']}【{g['section']}】原文 {len(full)} 字，gold 只取了 "
                                          f"{len(compact(g['evidence']))} 字")
            if re.match(r"^同[^，。；]{1,8}[。；]?$", g["evidence"].strip()):
                flag(split, q, "xref", f"gold 原文为“{g['evidence']}”")

        if q["type"] == "cross":
            missing = [g["drug"] for g in q["gold"] if compact(g["evidence"]) not in compact(q["answer"] or "")]
            if missing:
                flag(split, q, "cross", f"答案里缺 {'、'.join(missing)} 的原文")
        if q["type"] == "alias":
            words = [w.lower() for w in PINYIN_RE.findall(q["question"])]
            mapped = [pinyin[w] for w in words if w in pinyin]
            gold = {g["drug"] for g in q["gold"]}
            if not mapped:
                flag(split, q, "alias", f"拼音 {words} 在 drugs.tsv 里查不到")
            elif set(mapped) != gold:
                flag(split, q, "alias", f"拼音对应 {mapped}，gold 是 {sorted(gold)}")
        if q["type"] == "unanswerable":
            a = absence.get(q["qid"])
            if a is None:
                flag(split, q, "absent", "audit_v2.json 里没有这题的缺失检查")
            else:
                n = corpus_text.count(a["queried_attribute"])
                if n:
                    flag(split, q, "absent", f"属性词“{a['queried_attribute']}”在语料里出现 {n} 次")
        if q["type"] == "out_of_scope" and not PERSONAL_RE.search(q["question"]):
            flag(split, q, "scope", "问题里没有个人情境词")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(ROOT / "data/eval"))
    ap.add_argument("--corpus-dir", default=str(ROOT / "data/corpus"))
    ap.add_argument("--out", default=str(ROOT / "data/tmp/eval_screen.tsv"))
    args = ap.parse_args()
    eval_dir, corpus_dir = Path(args.eval_dir), Path(args.corpus_dir)

    questions = [(s, q) for s in ("dev", "test") for q in load_jsonl(eval_dir / f"{s}.jsonl")]
    chunks = load_jsonl(corpus_dir / "corpus_section.jsonl")
    with (corpus_dir / "drugs.tsv").open(encoding="utf-8") as f:
        drugs = list(csv.DictReader(f, delimiter="\t"))
    audit_path = eval_dir / "audit_v2.json"
    checks = json.loads(audit_path.read_text(encoding="utf-8")).get("absence_checks", []) if audit_path.exists() else []
    absence = {a["qid"]: a for a in checks}

    found = screen(questions, chunks, drugs, load_ocr_errors(corpus_dir), absence)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["qid", "split", "type", "check", "question", "detail"], delimiter="\t")
        w.writeheader()
        w.writerows(found)
    print(f"{len(questions)} 道题，{len({r['qid'] for r in found})} 道有疑点，共 {len(found)} 条 -> {out}")
    for check, n in Counter(r["check"] for r in found).most_common():
        print(f"  {check:10s} {n}")


if __name__ == "__main__":
    main()
