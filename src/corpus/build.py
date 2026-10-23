"""语料一键构建：OCR 结果 → 段落 → 条目/小节 → 三种切块 + 药名词典 → 统计与质检抽样。

用法：python -I src/corpus/build.py
前置：data/ocr/pages.jsonl 已由 src/extract.py 生成。各步骤的参数见对应脚本。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

import chunk  # noqa: E402
import clean
import segment
import stats

for step in (clean, segment, chunk, stats):
    print(f"== {step.__name__} ==", flush=True)
    sys.argv = [step.__file__]  # 各步骤用默认参数
    step.main()
