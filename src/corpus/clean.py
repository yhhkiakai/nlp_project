"""OCR 结果清洗：去页眉页脚、双栏排序、合并成段落、修正常见识别错误。

用法：python -I src/corpus/clean.py [--ocr data/ocr/pages.jsonl] [--out data/corpus/paragraphs.jsonl]

输入：src/extract.py 产出的逐页 OCR（每行文字带坐标）。
输出 jsonl 每行一个段落（按阅读顺序）：
  {"pid": 1203, "page": 61, "book_page": 42, "col": 0, "kind": "para",
   "text": "【检查】水分同药材，不得过12.0%。", "score": 0.97}
kind 取值：title（条目中文名）/ pinyin / latin / part（"饮片"标记）/ para（正文段落）
"""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

# 药材和饮片正文所在的 PDF 页范围（第 23 页是分部标题页，第 19~22 页是目录）
FIRST_PAGE, LAST_PAGE = 24, 434

CJK = r"一-鿿"
PINYIN_RE = re.compile(r"^[A-Z][a-z]+(?:\s?[A-Za-z]+)*(?:\s?[(（][A-Za-z\s]+[)）])?$")
LATIN_RE = re.compile(r"^[A-ZÖ][A-ZÖ\s.,\-]{2,}$")
FOOTER_RE = re.compile(r"^[\s·•.。°,，0-9]+$")

# 常见识别错误（只收录经核对无歧义的替换）
FIXES = [
    (re.compile(r"漫出物"), "浸出物"),
    (re.compile(r"饱制"), "炮制"),
    (re.compile(r"(?<=[\d.])μ1(?![\d])"), "μl"),       # 10μ1 → 10μl
    (re.compile(r"(?<=\d)rn(?=[lg])"), "m"),            # 1rnl → 1ml
    (re.compile(r"已烷"), "己烷"),                       # 正已烷、环已烷
    (re.compile(r"加人(?!参)"), "加入"),
    (re.compile(r"注人入?"), "注入"),                    # 含一处"注人入液相色谱仪"
    (re.compile(r"(?<=[移进])人"), "入"),
    (re.compile(r"切而"), "切面"),
    # 以下来自 12 页对照原图的抽查（种子 42），每条均核对过全语料无误伤
    (re.compile(r"茛菪|食蓉(?=碱)"), "莨菪"),
    (re.compile(r"瓜子金皂苷已"), "瓜子金皂苷己"),
    (re.compile(r"癥痕"), "癥瘕"),
    (re.compile(r"唢以"), "喷以"),
    (re.compile(r"毫菊"), "亳菊"),
    (re.compile(r"缬氮酸"), "缬氨酸"),
    (re.compile(r"夏科植物"), "豆科植物"),
    (re.compile(r"^〔([^〕]{2,6})〕"), r"【\1】"),       # 少数条目小节用〔〕
]


def fix_text(text: str) -> str:
    for pat, rep in FIXES:
        text = pat.sub(rep, text)
    return text


def is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def join_text(a: str, b: str) -> str:
    """拼接两段文字：中文直接连，英文单词之间补空格。"""
    if not a or not b:
        return a + b
    if re.match(r"[A-Za-z.,]", a[-1]) and re.match(r"[A-Za-z]", b[0]):
        return a + " " + b
    return a + b


def strip_header_footer(page: dict) -> list[dict]:
    """去掉页眉（"中国药典2025年版" + 当页药名）和页脚页码。"""
    lines, h = page["lines"], page["height"]
    heads = [l for l in lines if "药典" in l["text"] and l["box"][1] < 300]
    keep = []
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        yc = (y0 + y1) / 2
        if any(hb["box"][1] - 25 <= yc <= hb["box"][3] + 25 for hb in heads):
            continue
        if not heads and y1 < 190:  # 页眉没识别出来时按位置兜底
            continue
        if y0 > h - 110 and FOOTER_RE.match(l["text"]):
            continue
        keep.append(l)
    return keep


def group_rows(lines: list[dict]) -> list[dict]:
    """同一栏内，把纵向重叠的文字框合成一行（如标题"川""乌"被识别成两个框）。"""
    lines = sorted(lines, key=lambda l: (l["box"][1] + l["box"][3]) / 2)
    rows: list[list[dict]] = []
    for l in lines:
        y0, y1 = l["box"][1], l["box"][3]
        if rows:
            last = rows[-1]
            ly0 = min(x["box"][1] for x in last)
            ly1 = max(x["box"][3] for x in last)
            overlap = min(y1, ly1) - max(y0, ly0)
            if overlap > 0.5 * min(y1 - y0, ly1 - ly0):
                last.append(l)
                continue
        rows.append([l])
    out = []
    for r in rows:
        r.sort(key=lambda l: l["box"][0])
        text = r[0]["text"]
        for prev, cur in zip(r, r[1:]):
            a, b = text, cur["text"]
            sep = "" if a and b and is_cjk(a[-1]) and is_cjk(b[0]) else " "
            text = a + sep + b
        out.append({
            "box": [min(l["box"][0] for l in r), min(l["box"][1] for l in r),
                    max(l["box"][2] for l in r), max(l["box"][3] for l in r)],
            "text": text.strip(),
            "score": min(l["score"] for l in r),
        })
    return out


def book_page_of(pdf_page: int) -> int:
    """PDF 页码 → 书页码。扫描件缺书页 28~29（PDF 第 48 页是书页 27，第 49 页是书页 30）。"""
    return pdf_page - 21 if pdf_page <= 48 else pdf_page - 19


def footer_number(page: dict) -> int | None:
    for l in page["lines"]:
        if l["box"][1] > page["height"] - 110 and FOOTER_RE.match(l["text"]):
            digits = re.sub(r"\D", "", l["text"])
            if digits:
                return int(digits)
    return None


def column_rows(page: dict) -> list[dict]:
    """把一页拆成左右两栏，每栏内合并成行，并标注栏的左右边界。"""
    mid = page["width"] / 2
    lines = strip_header_footer(page)
    out = []
    for col in (0, 1):
        cl = [l for l in lines if ((l["box"][0] + l["box"][2]) / 2 > mid) == bool(col)]
        rows = group_rows(cl)
        if not rows:
            continue
        # 栏边界：取较宽行的左端/右端的中位数，避开缩进行和短行
        wide = [r for r in rows if r["box"][2] - r["box"][0] > 450] or rows
        left = statistics.median(sorted(r["box"][0] for r in wide)[: max(1, len(wide) // 2)])
        right = statistics.median(sorted(r["box"][2] for r in wide)[len(wide) // 2:])
        for r in rows:
            r.update(page=page["page"], col=col, left=left, right=right)
        out.extend(rows)
    return out


def centered(r: dict) -> bool:
    x0, _, x1, _ = r["box"]
    center = (r["left"] + r["right"]) / 2
    return abs((x0 + x1) / 2 - center) < 60 and x0 - r["left"] > 80


def classify(rows: list[dict]) -> None:
    """标出条目标题三行（中文名 / 拼音 / 拉丁名）和"饮片"标记。"""
    for r in rows:
        r["kind"] = "para"
    # 以拉丁名为锚点：拼音行常被识别错（如"Jie!""nnf"），全大写的拉丁名更稳定。
    # 较长的拉丁名占满栏宽、不居中，也可能折成两行。
    for i, r in enumerate(rows):
        if r["kind"] != "para" or not LATIN_RE.match(r["text"]) or i == 0:
            continue
        prev = rows[i - 1]
        if not (centered(prev) and len(prev["text"]) <= 20):
            continue
        r["kind"] = "latin"
        j = i + 1
        while j < len(rows) and j <= i + 2 and LATIN_RE.match(rows[j]["text"]):
            rows[j]["kind"] = "latin"
            j += 1
        j = i - 1
        if not re.search(f"[{CJK}]", rows[j]["text"]):  # 拼音行（可能缺失）
            rows[j]["kind"] = "pinyin"
            j -= 1
        if j >= 0 and centered(rows[j]) and len(rows[j]["text"]) <= 16 \
                and re.search(f"[{CJK}]", rows[j]["text"]):
            rows[j]["kind"] = "title"
    for r in rows:
        if r["kind"] == "para" and r["text"] in ("饮片", "饮 片"):
            r["kind"] = "part"


def build_paragraphs(rows: list[dict]) -> list[dict]:
    """按缩进和行尾留白把行合成段落；跨栏、跨页的段落自动接上。"""
    paras: list[dict] = []
    cur = None
    for r in rows:
        x0, _, x1, _ = r["box"]
        indented = x0 - r["left"] > 30
        if r["kind"] != "para":
            cur = None
            paras.append({**r, "rows": [r]})
            continue
        if cur is None or indented or cur["ends_short"]:
            cur = {**r, "rows": [r]}
            paras.append(cur)
        else:
            cur["text"] = join_text(cur["text"], r["text"])
            cur["rows"].append(r)
        cur["ends_short"] = x1 < r["right"] - 45
    return paras


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="data/ocr/pages.jsonl")
    ap.add_argument("--out", default="data/corpus/paragraphs.jsonl")
    args = ap.parse_args()

    pages = {}
    with open(args.ocr, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            pages[rec["page"]] = rec

    rows = []
    mismatched = []
    for p in range(FIRST_PAGE, LAST_PAGE + 1):
        num = footer_number(pages[p])
        if num is not None and num != book_page_of(p):
            mismatched.append((p, num))
        page_rows = column_rows(pages[p])
        classify(page_rows)
        rows.extend(page_rows)

    paras = build_paragraphs(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kinds = Counter()
    with out_path.open("w", encoding="utf-8") as f:
        for pid, para in enumerate(paras):
            text = fix_text(para["text"]) if para["kind"] == "para" else para["text"]
            kinds[para["kind"]] += 1
            f.write(json.dumps({
                "pid": pid, "page": para["page"], "book_page": book_page_of(para["page"]),
                "col": para["col"], "kind": para["kind"], "text": text,
                "score": round(min(r["score"] for r in para["rows"]), 4),
            }, ensure_ascii=False) + "\n")

    print(f"页 {FIRST_PAGE}-{LAST_PAGE}，行 {len(rows)}，段落 {len(paras)}，类型 {dict(kinds)}")
    if mismatched:
        print(f"页脚页码与推算不一致（多为页码识别错误）：{mismatched}")
    print(f"输出 {out_path}")


if __name__ == "__main__":
    main()
