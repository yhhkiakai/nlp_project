"""对单页做 OCR 试跑，评估识别质量和耗时。

用法：python -I tools/ocr_test.py <pdf路径> <页码(从1开始)> [dpi，默认 200]
输出：tools/probe_out/ocr_p<页码>.txt（按阅读顺序的文本）
"""
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf
from rapidocr import RapidOCR


def main() -> None:
    pdf_path = Path(sys.argv[1])
    page_no = int(sys.argv[2])
    dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    out_dir = Path(__file__).parent / "probe_out"
    out_dir.mkdir(exist_ok=True)

    doc = pymupdf.open(pdf_path)
    page = doc[page_no - 1]
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    img = np.stack([img] * 3, axis=-1)  # 模型要求 3 通道

    engine = RapidOCR()
    t0 = time.time()
    result = engine(img)
    elapsed = time.time() - t0

    # 双栏版式：按页面中线分左右栏，栏内按 y 坐标排序
    mid = pix.width / 2
    lines = []
    for box, text in zip(result.boxes, result.txts):
        x0 = min(p[0] for p in box)
        x1 = max(p[0] for p in box)
        y0 = min(p[1] for p in box)
        # 跨栏的行（标题、表格）宽度超过半页，单独标记
        if x1 - x0 > pix.width * 0.55:
            col = -1
        else:
            col = 0 if (x0 + x1) / 2 < mid else 1
        lines.append((col, y0, x0, text))

    def order(item):
        col, y0, x0, _ = item
        return (0 if col == -1 else col, y0, x0)

    lines.sort(key=order)
    text = "\n".join(f"[{'通' if c == -1 else ('左' if c == 0 else '右')}] {t}" for c, _, _, t in lines)
    out_file = out_dir / f"ocr_p{page_no}.txt"
    out_file.write_text(text, encoding="utf-8")

    scores = result.scores
    print(f"页 {page_no}  dpi={dpi}  图像 {pix.width}x{pix.height}")
    print(f"识别行数: {len(lines)}  平均置信度: {np.mean(scores):.3f}  最低: {np.min(scores):.3f}")
    print(f"OCR 耗时: {elapsed:.1f}s")
    print(f"输出: {out_file}")


if __name__ == "__main__":
    main()
