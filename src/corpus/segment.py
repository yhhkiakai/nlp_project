"""条目切分 + 小节切分：把清洗后的段落组织成 条目 → 部分（药材/饮片）→ 炮制品 → 【】小节。

用法：python -I src/corpus/segment.py [--paras data/corpus/paragraphs.jsonl] [--out data/corpus/entries.jsonl]

输出 jsonl 每行一个条目：
  {"entry_id": 61, "drug": "川牛膝", "aliases": [], "pinyin": "Chuanniuxi", "latin": "CYATHULAE RADIX",
   "page": 60, "book_page": 41,
   "sections": [{"part": "药材", "variant": null, "section": "来源", "page": 60, "text": "本品为……"}, ...]}

小节名取【】中的文字；条目开头"本品为……"的来源描述记为"来源"。
饮片下的炮制品（如"酒川牛膝 取川牛膝片……"）记在 variant 字段，其后的小节都归这个炮制品。
"【鉴别】【检查】【含量测定】同药材。"这类引用句，按其中每个【】各生成一个小节，正文保留原句。
"""
import argparse
import csv
import json
import re
from pathlib import Path

CJK = "一-鿿"
TAG_RE = re.compile(r"【([^】]{1,10})】")
# 炮制品名开头：2~8 个汉字后紧跟"取/除去/将"或【，如"酒川牛膝取川牛膝片""人参片【性状】"
VARIANT_RE = re.compile(rf"^([{CJK}]{{2,8}}?)\s?(?=取|除去|将|【)")
# 含量测定、鉴别里的小标题，形式和炮制品名一样，要排除
NOT_VARIANT = ("制备", "测定", "检测", "试验", "溶液", "条件", "膨胀度", "本品", "供试", "对照")
ALIAS_RE = re.compile(r"^(.+?)[(（](.+?)[)）]$")

TITLE_FIXES = Path(__file__).with_name("title_fixes.tsv")

# 扫描件缺书页 28~29：大蓟炭、大腹皮、山麦冬整条缺失，山豆根缺标题和前半部分。
# PDF 第 49 页从山豆根【含量测定】中间开始（苦参碱、"有毒"、"消肿利咽"，目录页码 29），
# 在此另起条目，否则会接到上一条"大蓟"后面。
GAP_ENTRIES = {49: {"title": "山豆根", "pinyin": "Shandougen",
                    "latin": "SOPHORAE TONKINENSIS RADIX ET RHIZOMA", "section": "含量测定"}}


def load_title_fixes() -> dict[tuple[int, str, str], tuple[str, str]]:
    """人工核对过的条目名修正表：(PDF页, OCR中文名, OCR拼音) → (正确中文名, 正确拼音)。"""
    if not TITLE_FIXES.exists():
        return {}
    fixes = {}
    with TITLE_FIXES.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (int(row["pdf_page"]), row["ocr_title"], row["ocr_pinyin"])
            fixes[key] = (row["fixed_title"], row["fixed_pinyin"])
    return fixes


def same_drug(name: str, drug: str) -> bool:
    """与条目名相同，或等长且只差一个字（条目名或正文有一处识别错，如"芜花/莞花"）。"""
    return len(name) == len(drug) and sum(a != b for a, b in zip(name, drug)) <= 1


def variant_name(text: str, drug: str) -> str | None:
    """判断段落是否以炮制品名开头，返回该名称（可能就是条目名本身，由调用方用 same_drug 区分）。"""
    m = VARIANT_RE.match(text)
    if not m:
        return None
    name = m.group(1)
    if any(w in name for w in NOT_VARIANT) or not set(name) & set(drug):
        return None
    return name


def new_entry(entry_id: int, head: list[dict], fixes: dict) -> dict:
    title = next((p["text"] for p in head if p["kind"] == "title"), "")
    pinyin = next((p["text"] for p in head if p["kind"] == "pinyin"), "")
    latin = " ".join(p["text"] for p in head if p["kind"] == "latin")
    first = head[0]
    title, pinyin = fixes.get((first["page"], title, pinyin), (title, pinyin))
    title = title.replace("（", "(").replace("）", ")")
    aliases = []
    m = ALIAS_RE.match(title)
    if m:  # "土鳖虫(䗪虫)" → 药名 土鳖虫，别名 䗪虫
        title, aliases = m.group(1), [m.group(2)]
    return {"entry_id": entry_id, "drug": title, "aliases": aliases, "pinyin": pinyin, "latin": latin,
            "page": first["page"], "book_page": first["book_page"], "sections": []}


class Segmenter:
    def __init__(self, fixes: dict):
        self.fixes = fixes
        self.entries: list[dict] = []
        self.entry = None
        self.part = "药材"
        self.variant = None
        self.cur = None  # 当前小节，续行往这里拼

    def start_entry(self, head: list[dict]) -> None:
        self.entry = new_entry(len(self.entries), head, self.fixes)
        self.entries.append(self.entry)
        self.part, self.variant, self.cur = "药材", None, None

    def add_section(self, name: str, text: str, para: dict) -> None:
        self.cur = {"part": self.part, "variant": self.variant, "section": name,
                    "page": para["page"], "text": text}
        self.entry["sections"].append(self.cur)

    def feed(self, para: dict) -> None:
        text = para["text"].strip()
        if self.entry is None or not text:
            return
        if para["kind"] == "part":
            self.part, self.variant, self.cur = "饮片", None, None
            return
        if self.part == "饮片":
            name = variant_name(text, self.entry["drug"])
            if name:
                self.variant = None if same_drug(name, self.entry["drug"]) else name
                text = text[len(name):].lstrip()
                if not text.startswith("【"):  # "酒川牛膝 取川牛膝片，照酒炙法炒干。"即炮制方法
                    self.add_section("炮制", text, para)
                    return
        tags = list(TAG_RE.finditer(text))
        if tags and tags[0].start() == 0:
            if len(tags) >= 2 and re.search(r"同.{1,8}。?$", text):
                # "【鉴别】(除横切面外)【检查】(总灰分)【含量测定】同药材。" → 每个小节一条，正文保留原句
                for t in tags:
                    self.add_section(t.group(1), text, para)
                return
            name, body = tags[0].group(1), text[tags[0].end():].lstrip()
            if name == "炮制" and self.part == "饮片":
                vname = variant_name(body, self.entry["drug"])
                if vname and not same_drug(vname, self.entry["drug"]):  # "【炮制】干漆炭 取干漆，……"
                    self.variant = vname
                    body = body[len(vname):].lstrip()
            self.add_section(name, body, para)
            return
        if self.cur is None:
            self.add_section("来源", text, para)
        else:  # 续行：(2)取本品……、总灰分 不得过……、含量测定的小标题等
            self.cur["text"] = f"{self.cur['text']}\n{text}" if self.cur["text"] else text


def segment(paras: list[dict], fixes: dict) -> list[dict]:
    seg = Segmenter(fixes)
    gaps = dict(GAP_ENTRIES)
    i = 0
    while i < len(paras):
        gap = gaps.pop(paras[i]["page"], None)
        if gap:
            head = [{**paras[i], "kind": k, "text": gap[k]} for k in ("title", "pinyin", "latin")]
            seg.start_entry(head)
            seg.entry["incomplete"] = True
            seg.add_section(gap["section"], "", paras[i])
        if paras[i]["kind"] in ("title", "pinyin", "latin"):
            j = i
            while j < len(paras) and paras[j]["kind"] in ("title", "pinyin", "latin"):
                j += 1
            seg.start_entry(paras[i:j])
            i = j
            continue
        seg.feed(paras[i])
        i += 1
    return seg.entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paras", default="data/corpus/paragraphs.jsonl")
    ap.add_argument("--out", default="data/corpus/entries.jsonl")
    args = ap.parse_args()

    with open(args.paras, encoding="utf-8") as f:
        paras = [json.loads(line) for line in f]
    fixes = load_title_fixes()
    entries = segment(paras, fixes)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    n_sec = sum(len(e["sections"]) for e in entries)
    n_var = len({(e["entry_id"], s["variant"]) for e in entries for s in e["sections"] if s["variant"]})
    no_title = [e["page"] for e in entries if not e["drug"]]
    print(f"条目 {len(entries)}，小节 {n_sec}，炮制品 {n_var}，已应用名称修正 {len(fixes)} 条")
    if no_title:
        print(f"缺中文名的条目（PDF 页）：{no_title}")
    print(f"输出 {out_path}")


if __name__ == "__main__":
    main()
