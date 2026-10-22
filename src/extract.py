"""扫描版 PDF 逐页 OCR，保存原始识别结果（文字 + 坐标 + 置信度）。

用法：python -I src/extract.py <pdf路径> [--out data/ocr/pages.jsonl] [--dpi 200] [--start 1] [--end N]

输出 jsonl 每行一页：
  {"page": 31, "width": 1653, "height": 2267, "dpi": 200, "seconds": 4.6,
   "lines": [{"box": [x0, y0, x1, y1], "text": "...", "score": 0.98}, ...]}

支持断点续跑：已写入的页会跳过。阅读顺序、栏位划分留给 clean.py 处理。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pymupdf
from rapidocr import RapidOCR


def done_pages(out_path: Path) -> set[int]:
    if not out_path.exists():
        return set()
    pages = set()
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pages.add(json.loads(line)["page"])
    return pages


def ocr_page(engine: RapidOCR, page: pymupdf.Page, dpi: int) -> dict:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    img = np.stack([img] * 3, axis=-1)  # 模型要求 3 通道

    t0 = time.time()
    result = engine(img)
    seconds = time.time() - t0

    lines = []
    if result.boxes is not None:
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            lines.append({
                "box": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))],
                "text": text,
                "score": round(float(score), 4),
            })
    return {"width": pix.width, "height": pix.height, "dpi": dpi,
            "seconds": round(seconds, 2), "lines": lines}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default="data/ocr/pages.jsonl")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--start", type=int, default=1, help="起始页（从 1 开始）")
    ap.add_argument("--end", type=int, default=0, help="结束页（含），0 表示到最后")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    end = args.end or doc.page_count
    skip = done_pages(out_path)
    todo = [p for p in range(args.start, end + 1) if p not in skip]
    print(f"总页数 {doc.page_count}，本次范围 {args.start}-{end}，已完成 {len(skip)}，待处理 {len(todo)}", flush=True)

    engine = RapidOCR()
    t_all = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, page_no in enumerate(todo, 1):
            rec = {"page": page_no, **ocr_page(engine, doc[page_no - 1], args.dpi)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()  # 每页落盘，中断后可续跑
            if i % 10 == 0 or i == len(todo):
                avg = (time.time() - t_all) / i
                print(f"[{i}/{len(todo)}] page {page_no}  {avg:.1f}s/页  "
                      f"预计剩余 {avg * (len(todo) - i) / 60:.1f} 分钟", flush=True)
    print(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟，输出 {out_path}")


if __name__ == "__main__":
    main()
