"""探测大 PDF 的结构：是否有文字层、图片占比、页面内容样例。

用法：python -I tools/probe_pdf.py <pdf路径> [抽样页数，默认 20]
只读不写原文件；样例文本输出到 tools/probe_out/。
"""
import sys
import time
from pathlib import Path

import pymupdf


def main() -> None:
    if len(sys.argv) < 2:
        print("用法: python -I tools/probe_pdf.py <pdf路径> [抽样页数]")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    out_dir = Path(__file__).parent / "probe_out"
    out_dir.mkdir(exist_ok=True)

    t0 = time.time()
    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    print(f"文件: {pdf_path.name}  大小: {pdf_path.stat().st_size / 1e6:.1f} MB")
    print(f"总页数: {n_pages}  打开耗时: {time.time() - t0:.2f}s")
    print(f"元数据: {doc.metadata}")

    # 目录（书签）对按条目切分很关键
    toc = doc.get_toc()
    print(f"书签条数: {len(toc)}")
    for level, title, page in toc[:30]:
        print(f"  {'  ' * (level - 1)}{title}  -> p{page}")

    # 均匀抽样页面，统计文字量与图片数
    step = max(1, n_pages // n_samples)
    sample_ids = list(range(0, n_pages, step))[:n_samples]
    no_text = 0
    print("\n页码  字符数  图片数")
    for i in sample_ids:
        page = doc[i]
        text = page.get_text("text")
        n_chars = len(text.strip())
        n_imgs = len(page.get_images(full=False))
        if n_chars < 50:
            no_text += 1
        print(f"{i + 1:>5}  {n_chars:>6}  {n_imgs:>5}")
        (out_dir / f"page_{i + 1:05d}.txt").write_text(text, encoding="utf-8")

    print(f"\n抽样 {len(sample_ids)} 页，其中几乎无文字的页: {no_text}")
    if no_text > len(sample_ids) * 0.5:
        print("判断: 很可能是扫描版（需要 OCR）")
    else:
        print("判断: 有文字层，可直接提取")
    print(f"样例文本已写入: {out_dir}")
    print(f"总耗时: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
