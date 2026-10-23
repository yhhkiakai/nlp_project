"""解析目录页（"品名目次"，PDF 第 19~22 页），得到 药名 → 书页码，用于核对条目切分是否漏条。

目录是三栏排版，每行形如"丁公藤……………3"。部分行识别成了乱码（倒置文字、点线吞掉数字），
这些行直接丢弃；目录只用来核对，不作为条目来源。
目录还列了"植物油脂和提取物"（书页 419 起）等本 PDF 没有的部分，按书页码过滤掉。
"""
import json
import re

from clean import group_rows

TOC_PAGES = (19, 20, 21, 22)
COLUMNS = ((0, 590), (590, 1060), (1060, 10_000))  # 三栏的 x 中心范围
ENTRY_RE = re.compile(r"([一-鿿()（）]{1,12}?)[…·.\s]{2,}(\d{1,3})(?!\d)")


def parse_toc(ocr_path: str, max_book_page: int) -> dict[str, int]:
    pages = {}
    with open(ocr_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["page"] in TOC_PAGES:
                pages[rec["page"]] = rec
    toc: dict[str, int] = {}
    for p in TOC_PAGES:
        for lo, hi in COLUMNS:
            lines = [l for l in pages[p]["lines"] if lo <= (l["box"][0] + l["box"][2]) / 2 < hi]
            for row in group_rows(lines):
                text = row["text"].replace(" ", "")
                # 有的行把相邻栏粘在一起（"厚朴花……272桔梗……297"），用 finditer 全部取出
                for m in ENTRY_RE.finditer(text):
                    name, page = m.group(1), int(m.group(2))
                    if page <= max_book_page:
                        toc[name] = page
    return toc
