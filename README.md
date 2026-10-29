# 中国药典 2025 一部问答：领域 RAG 与非大模型基线对比

课程项目方向 A（领域 RAG 问答）。语料是《中国药典》2025 年版一部（药材和饮片）的扫描版 PDF，经 OCR、清洗、按条目和小节切分，得到 613 个药材条目、7408 个小节块。在自建的 200 道问答题（dev 50 / test 150）上，比较五种检索方式和四种问答系统：

* 检索：BM25（jieba 分词、jieba + 药名词典、字二元组）、word2vec 平均、bge-small-zh 向量检索，各在三种切块（整条目 entry、按小节 section、固定 300 字 fixed）上跑
* 问答：规则问答（不用大模型）、无检索大模型（llm-norag）、RAG、不要求拒答的 RAG（rag-norefuse）。大模型为 DeepSeek `deepseek-flash`，temperature 0

## 一、复现主结果（一条命令）

主结果是 test 集 150 题的检索和问答指标。大模型的回答已经存在 `outputs/test/` 里，复现主结果不调用任何付费 API，也不需要 GPU。

1. 准备 Python 3.13（我们用 3.13.12 测试）。评测这一步只用标准库；装依赖只是为了后面重跑各系统：

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux / macOS：source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. 从网盘下载数据包 `corpus_ocr_20261029.zip`（3.1MB），在项目根目录解压，得到 `data/corpus/` 下 6 个语料文件和 `data/ocr/pages.jsonl`（OCR 结果）。网盘链接： https://pan.baidu.com/s/1WNRL1OaKdj3IneDuYxoiYA?pwd=pge7 提取码: pge7

3. 在项目根目录执行：

   ```bash
   python run.py --mode evaluate --split test --config config/eval_frozen.json
   ```

   几秒内跑完，最后几行是：

   ```
   Evaluated 19 files / 150 questions: calibrated
   Wrote CSV, SVG figures and generated report: results\test
   ```

   `--config config/eval_frozen.json` 不能省：它是在 dev 上校准后冻结的答案判分阈值（字符 F1 ≥ 0.21）。不写这个参数时，`run.py` 默认用未校准的 `config/eval.json`（阈值 0.5），数字会不同。

### 预期输出

结果写到 `results/test/`：`metrics.csv`（全部指标，含分题型）、`answer_scores.jsonl` 和 `retrieval_scores.jsonl`（逐题分数）、`retrieval_recall5.svg`、`answer_accuracy.svg`、`评估报告_自动生成.md`。运行日志写到 `logs/`。

主要数字如下（摘自 `results/test/metrics.csv` 中 type 为 ALL 的行）。检索只算 120 道可答题；问答算全部 150 题，其中 30 道应拒答。

| 检索器 | 切块 | R@1 | R@5 | MRR |
| --- | --- | --- | --- | --- |
| bge-small-zh | section | 0.575 | 0.762 | 0.679 |
| bm25-bigram | section | 0.408 | 0.617 | 0.551 |
| bm25-jieba | section | 0.375 | 0.625 | 0.527 |
| bm25-jieba-dict | section | 0.367 | 0.625 | 0.501 |
| w2v-avg | section | 0.000 | 0.029 | 0.018 |
| bm25-bigram | entry | 0.692 | 0.825 | 0.780 |
| bge-small-zh | entry | 0.667 | 0.771 | 0.752 |

| 系统 | 可答题正确率 | 应拒答题拒答率 | 误拒率 | 引用准确率 |
| --- | --- | --- | --- | --- |
| rule | 0.975 | 0.367 | 0.000 | — |
| rag | 0.767 | 0.733 | 0.125 | 0.867 |
| rag-norefuse | 0.783 | 0.600 | 0.067 | 0.812 |
| llm-norag | 0.708 | 0.167 | 0.042 | 0.000 |

重跑结果应与上表和仓库里的 `results/test/` 完全一致。`metrics.json` 记录了题集、配置、各输出文件的 SHA-256，路径都相对项目根目录。

dev 集同理，把 `--split test` 换成 `--split dev`。dev 只用来校准阈值，不报告最终结果。

## 二、从语料重跑各系统（可选）

下面每一步都会覆盖 `outputs/test/` 里对应的文件。命令都在项目根目录执行，需要先完成第一节的第 1、2 步。

**非大模型基线**（BM25、word2vec、规则问答），CPU 约 30 秒，然后自动评测：

```bash
python run.py --mode baseline --split test --config config/eval_frozen.json
```

重跑后检索结果逐字节不变；规则问答只有耗时字段会变，所以 `metrics.csv` 里只有耗时两列不同。

**bge 向量检索**，CPU 约 2 分钟。第一次运行会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5`（约 92MB）到 `data/models/huggingface/`；国内网络下载不了时，先设 `HF_ENDPOINT=https://hf-mirror.com`：

```bash
python -I src/rag/run.py --queries data/eval/test.jsonl --out-dir outputs/test --device cpu
```

重跑后分数有浮点级差异，检索指标不变。

**大模型生成**（rag、rag-norefuse、llm-norag），要调用 DeepSeek API，会产生费用。test 150 题三套方案合计约 14 万输入 token、3.3 万输出 token。API Key 只放环境变量，不写进任何文件：

```bash
set DEEPSEEK_API_KEY=你的密钥          # PowerShell：$env:DEEPSEEK_API_KEY="你的密钥"
python -I src/rag/generate.py --queries data/eval/test.jsonl --out-dir outputs/test --retrieval-file outputs/test/retrieval_bge-small-zh_section.jsonl
python run.py --mode evaluate --split test --config config/eval_frozen.json
```

回答缓存在 `data/cache/llm_responses.jsonl`，同一提示再跑不重复计费。temperature 为 0，但 API 端不保证逐字相同，重新生成后问答指标可能有小幅变化。

也可以一条命令跑完基线、bge 和大模型：`python run.py --mode full --split test --config config/eval_frozen.json --allow-paid-api`。

### 从 OCR 结果重建语料

语料由 OCR 结果经 `src/corpus/` 里的 4 个脚本生成。OCR 结果 `data/ocr/pages.jsonl` 已在第一节的数据包里：

```bash
python run.py --mode baseline --split test --config config/eval_frozen.json --ocr data/ocr/pages.jsonl
```

它先重建 `data/corpus/`，再跑基线和评测。我们核对过，重建出的语料与数据包里的语料逐字节一致。

### 从 PDF 开始 OCR

PDF也可在网盘链接里与数据集一同获取。拿到 PDF 后：

```bash
python -I src/extract.py 药典PDF路径 --out data/ocr/pages.jsonl
```

RapidOCR，200dpi，434 页 CPU 约 33 分钟，中断后再执行会跳过已识别的页。

## 三、随机性与种子

* `run.py` 给子进程设 `PYTHONHASHSEED=42`
* word2vec：`seed=42`、`workers=1`，并把 gensim 默认的 `hash()` 换成 crc32（`src/baseline/w2v.py`），否则固定种子也复现不了
* 题集划分和人工抽样：`seed=42`（`src/eval/build_questions_v2.py`、`src/eval/human_sample.py`）
* 大模型：temperature 0，thinking 关闭，`max_tokens=512`
* BM25、规则问答、bge 检索本身没有随机性

## 四、网页演示（demo）

输入一个问题，并排显示规则问答、BM25、bge 检索、RAG、无检索大模型的结果。只监听本机：

```bash
python -I -X utf8 src/demo/app.py
```

约 30 秒加载完后打开 http://127.0.0.1:8000 。没有设置 `DEEPSEEK_API_KEY` 时，只禁用 RAG 和无检索大模型两栏。页面上的预设问题包括普通例和难例。演示不写 `outputs/`，不影响评测结果。

## 五、测试

```bash
python -X utf8 -m unittest discover -s src/eval -p "test_*.py"
python -X utf8 -m unittest discover -s src/rag -p "test_*.py"
python -X utf8 -m unittest discover -s src/demo -p "test_*.py"
```

都是离线测试，不调用 API。人工评分一致率（50 条，一致率 78%，κ=0.444）可以这样重算：

```bash
python src/eval/human_sample.py agreement --labels results/human_test_all/blind_review.jsonl --key results/human_test_all/PRIVATE_auto_key.jsonl --out results/test/human_agreement.json
```

## 六、目录

| 路径 | 内容 |
| --- | --- |
| `run.py` | 一键入口：语料重建（可选）→ 题集审计 → 各系统 → 评测 → 汇总 |
| `src/extract.py` | PDF 逐页 OCR |
| `src/corpus/` | 清洗、条目与小节切分、三种切块、药名词典、统计 |
| `src/baseline/` | BM25 三种分词、word2vec 平均、规则问答 |
| `src/rag/` | bge 检索、DeepSeek 调用、提示、引用校验、回答缓存 |
| `src/eval/` | 题集构建与审计、指标、评测、人工抽样与一致率、汇总 |
| `src/demo/` | 网页演示 |
| `tools/` | PDF 探测、OCR 试跑、题集初筛 |
| `config/` | 评测配置；`eval_frozen.json` 为 dev 校准后冻结的配置 |
| `data/eval/` | 200 道题（dev 50 / test 150）、来源与审计记录 |
| `outputs/{dev,test}/` | 各系统的检索和回答输出（评测输入） |
| `results/` | 评测结果、人工评分记录 |
| `docs/` | 分工、人工评分操作说明 |

不进提交包的：`data/corpus/`（语料）、 `data/ocr/`（OCR 结果）和药典 PDF在网盘数据包里； bge 模型权重由第二节的命令从 Hugging Face 下载。
