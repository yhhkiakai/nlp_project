"""规则问答基线：不用任何模型，靠药名词典 + 关键词规则直接返回药典原文。

流程：
  1. 越界判断：问的是个人用药建议（"我最近失眠该吃什么药"）→ 拒答
  2. 药名识别：用 drugs.tsv 里的正名、别名、炮制品名、拼音、拉丁名做正向最大匹配。
     药名后面紧跟剂型字（丸、散、颗粒……）的不算，那是成方制剂，不在本语料里；只认出这种药名时拒答
  3. 小节识别：先找问题里有没有小节名，没有就查 SECTION_KEYWORDS 关键词表
  4. 取块：在按小节切块的语料里找 (药名, 小节)。问的是炮制品就优先取它的块，否则优先药材部分。
     认出药名但认不出小节时，在该药的块里用 BM25 取第 1 名
  5. 一个药名都认不出时，用 BM25 全库检索取第 1 名，分数低于 --min-score 就拒答

用法（交互试问）：python -I src/baseline/rule_qa.py 人参怎么保存 "䗪虫一次用多少克"
批量跑由 src/baseline/run.py 调用，输出格式见 docs/分工.md 的"系统答案"。
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

import analyzers  # noqa: E402
from bm25 import BM25  # noqa: E402

# 关键词 → 小节；按顺序匹配，先命中的优先。小节名本身另外匹配，优先级最高
SECTION_KEYWORDS = {
    "贮藏": ["保存", "储存", "贮存", "存放", "储藏", "保管", "怎么放"],
    "用法与用量": ["用量", "剂量", "多少克", "用多少", "吃多少", "服多少", "怎么吃", "怎么用", "怎么服", "用法"],
    "注意": ["禁忌", "不宜", "不能", "一起吃", "一起用", "同用", "合用", "同服", "孕妇", "慎用", "副作用"],
    "性味与归经": ["归经", "归什么经", "性味", "味道", "寒性", "热性", "凉性", "温性"],
    "功能与主治": ["功效", "作用", "功能", "主治", "治什么", "治疗", "有什么用", "好处", "用途"],
    "来源": ["来源", "什么植物", "哪种植物", "什么动物", "什么科", "哪个科", "入药部位", "什么部位", "采收", "采挖",
           "学名"],
    "性状": ["长什么样", "什么样子", "外观", "颜色", "形状", "气味", "闻起来"],
    "炮制": ["炮制", "怎么制", "怎么加工", "加工", "怎么炒", "怎么做"],
    "检查": ["水分", "灰分", "杂质", "重金属", "农药残留", "二氧化硫", "黄曲霉"],
    "浸出物": ["浸出物"],
    "含量测定": ["含量"],
    "鉴别": ["鉴别", "显微", "薄层"],
}
# 少数条目用的是不同的小节名，主小节找不到时依次尝试
SECTION_FALLBACK = {"性味与归经": ["性味"], "注意": ["禁忌"], "功能与主治": ["用途"]}
# 药名后紧跟这些字时，问的是成方制剂（六味地黄丸、复方丹参滴丸），不当作药名
DOSAGE_FORMS = ("滴丸", "丸", "散", "汤", "膏", "丹", "颗粒", "胶囊", "口服液", "注射液", "糖浆", "冲剂", "酊", "片")
OUT_OF_SCOPE_RE = re.compile(
    r"(我|孩子|小孩|宝宝|老人|家人|爸|妈|老婆|老公).{0,15}(该|应该|能|可以|要|需要)?(吃|用|服|喝)(什么|哪|啥)"
    r"|怎么治|如何治疗|能治好|推荐.{0,4}药|开.{0,2}方子?|给我.{0,4}(药|方)")
PREFIX_RE = re.compile(r"^[^【]*【[^】]+】")
CJK_RE = re.compile(r"[㐀-䶿一-鿿]")


def load_names(drugs_tsv: str) -> dict[str, tuple[str, str | None]]:
    """名称 → (正名, 炮制品名)。拼音、拉丁名转小写。"""
    names: dict[str, tuple[str, str | None]] = {}
    with open(drugs_tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            drug = r["drug"]
            for v in filter(None, r["variants"].split("|")):
                names.setdefault(v, (drug, v))
            for n in [drug, *filter(None, r["aliases"].split("|")), r["pinyin"].lower(), r["latin"].lower()]:
                if n:
                    names.setdefault(n, (drug, None))
    return names


class RuleQA:
    def __init__(self, section_chunks: list[dict], drugs_tsv: str, min_score: float = 8.0,
                 drug_dict: str = analyzers.DRUG_DICT):
        self.chunks = section_chunks
        self.names = load_names(drugs_tsv)
        self.max_len = max(len(n) for n in self.names if CJK_RE.search(n))
        # 拼音和拉丁名前后不能紧挨字母，长的优先（"ginseng folium" 先于 "ginseng"）。
        # 不用 \b：汉字也算 \w，"huangqi的" 中间没有 \b
        ascii_names = sorted((n for n in self.names if n.isascii()), key=len, reverse=True)
        self.ascii_re = re.compile(r"(?<![a-z])(" + "|".join(map(re.escape, ascii_names)) + r")(?![a-z])")
        self.min_score = min_score
        self.by_drug: dict[str, list[int]] = {}
        for i, c in enumerate(section_chunks):
            self.by_drug.setdefault(c["drug"], []).append(i)
        self.tokenize = analyzers.get("jieba-dict", drug_dict)
        self.bm25 = BM25([self.tokenize(c["text"]) for c in section_chunks])

    def find_drugs(self, q: str) -> tuple[list[tuple[str, str | None]], list[str]]:
        """正向最大匹配找出问题里的药名，按出现顺序去重。
        返回 (药名列表, 成方制剂里出现的药名)：后者是紧跟剂型字、被跳过的药名，如"六味地黄丸"里的"地黄"。"""
        found, patent, i = [], [], 0
        while i < len(q):
            for n in range(min(self.max_len, len(q) - i), 1, -1):
                hit = self.names.get(q[i:i + n])
                if hit:
                    if q.startswith(DOSAGE_FORMS, i + n):
                        patent.append(hit[0])
                    else:
                        found.append(hit)
                    i += n
                    break
            else:
                i += 1
        found += [self.names[m] for m in self.ascii_re.findall(q.lower())]
        return list(dict.fromkeys(found)), patent

    @staticmethod
    def find_section(q: str) -> str | None:
        for sec in sorted(SECTION_KEYWORDS, key=len, reverse=True):
            if sec in q:
                return sec
        for sec, words in SECTION_KEYWORDS.items():
            if any(w in q for w in words):
                return sec
        return None

    def pick_chunk(self, drug: str, variant: str | None, section: str) -> int | None:
        """按 炮制品 > 药材 > 其他饮片 的优先级取该药该小节的块。"""
        idxs = self.by_drug.get(drug, [])
        for sec in [section, *SECTION_FALLBACK.get(section, [])]:
            cands = [i for i in idxs if self.chunks[i]["section"] == sec]
            if cands:
                rank = lambda i: (self.chunks[i]["variant"] != variant, self.chunks[i]["part"] != "药材")
                return min(cands, key=rank)
        return None

    def answer(self, q: str) -> dict:
        """返回 {"answer", "refused", "citations", "reason"}；reason 说明走了哪条规则，便于错误分析。"""
        if OUT_OF_SCOPE_RE.search(q):
            return self._refuse("越界：个人用药建议")
        drugs, patent = self.find_drugs(q)
        section = self.find_section(q)
        if not drugs and patent:
            return self._refuse(f"问的是成方制剂（含 {'、'.join(patent)}），不在本语料里")
        if not drugs:
            scores = self.bm25.scores(self.tokenize(q))
            best = int(scores.argmax())
            if scores[best] < self.min_score:
                return self._refuse(f"未识别药名，BM25 最高分 {scores[best]:.2f} 低于阈值")
            return self._reply([best], "未识别药名，BM25 全库第 1 名")
        picked = []
        for drug, variant in drugs:
            if section:
                i = self.pick_chunk(drug, variant, section)
            else:
                scores = self.bm25.scores(self.tokenize(q))
                i = max(self.by_drug.get(drug, []), key=lambda j: scores[j], default=None)
            if i is not None:
                picked.append(i)
        if not picked:
            return self._refuse(f"识别到 {'、'.join(d for d, _ in drugs)}，但没有【{section}】")
        how = f"小节 {section}" if section else "未识别小节，药内 BM25 第 1 名"
        return self._reply(picked, f"药名 {'、'.join(d for d, _ in drugs)}；{how}")

    def _reply(self, idxs: list[int], reason: str) -> dict:
        parts = []
        for i in idxs:
            c = self.chunks[i]
            body = PREFIX_RE.sub("", c["text"])
            parts.append(f"{c['drug']}：{body}" if len(idxs) > 1 else body)
        return {"answer": "\n".join(parts), "refused": False,
                "citations": [self.chunks[i]["chunk_id"] for i in idxs], "reason": reason}

    @staticmethod
    def _refuse(reason: str) -> dict:
        return {"answer": "根据《中国药典》2025 年版一部的药材和饮片部分无法回答这个问题。", "refused": True,
                "citations": [], "reason": reason}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--corpus", default=str(analyzers.ROOT / "data/corpus/corpus_section.jsonl"))
    ap.add_argument("--drugs", default=str(analyzers.ROOT / "data/corpus/drugs.tsv"))
    ap.add_argument("--min-score", type=float, default=8.0)
    args = ap.parse_args()
    with open(args.corpus, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    qa = RuleQA(chunks, args.drugs, args.min_score)
    for q in args.questions:
        r = qa.answer(q)
        print(f"问：{q}\n答：{r['answer']}\n   引用 {r['citations']}；{r['reason']}\n")


if __name__ == "__main__":
    main()
