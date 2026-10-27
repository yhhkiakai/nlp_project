# RAG 模块

本目录实现方面二的 BGE 向量检索、OpenAI 兼容大模型调用、两套 RAG 提示、无检索对照、回答缓存和引用校验。输出遵循 `docs/分工.md` 的 JSONL 字段；额外的 `citation_check` 与 `cached` 字段用于排错，评测脚本可以忽略。

## Python 环境

以下命令均在项目根目录执行。建议使用独立虚拟环境：

```powershell
cd D:\NLP\nlp_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 PowerShell 阻止激活脚本，可只对当前终端临时放开：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

验证依赖：

```powershell
python -c "import numpy, torch, sentence_transformers; print('环境正常')"
python -m unittest discover -s src/rag -p test_rag.py -v
```

最后应显示 `OK`。退出虚拟环境使用 `deactivate`。

## BGE 配置

在项目依赖环境中安装根目录 `requirements.txt`。首次运行会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5` 权重；可通过 `--device` 指定 `cpu` 或 `cuda`，也可用 `RAG_EMBEDDING_DEVICE` 设置默认设备。可用 `RAG_EMBEDDING_REVISION` 固定模型 revision。权重、向量和回答缓存都保存在忽略跟踪的 `data/` 下。

语料目录查找顺序为：命令行 `--corpus-dir`、环境变量 `RAG_CORPUS_DIR`、`data/corpus`、项目根目录下最新的 `corpus_*/data/corpus`。因此当前粘入的 `corpus_20261023` 无需复制即可使用。

## 运行

产出三种切块的向量检索结果：

```powershell
python -I src/rag/run.py
```

只运行 section 切块，且每题只输出前 5 个检索结果：

```powershell
python -I src/rag/run.py --corpora section --k 5
```

`--k` 控制检索输出深度（1-10）。输出默认写入 `outputs/`；BGE 向量缓存写入 `data/`。命令可通过 `--queries`、`--corpus-dir`、`--out-dir` 覆盖路径。

## DeepSeek V4.1 Flash 配置

项目默认使用：

- API 地址：`https://api.deepseek.com`
- 模型标识：`deepseek-flash`
- 思考模式：`disabled`，适合需要低延迟和简短有依据回答的 RAG 实验

生成器使用 OpenAI Chat Completions 兼容接口。API Key 只放环境变量，不写入 `.py`、README、命令脚本或 Git：

```powershell
$env:DEEPSEEK_API_KEY = "在 DeepSeek 控制台创建的密钥"
```

该设置只对当前 PowerShell 窗口有效，关闭窗口后自动失效。检查是否设置成功时不要打印完整 Key：

```powershell
if ($env:DEEPSEEK_API_KEY) { "DeepSeek Key 已设置，长度=$($env:DEEPSEEK_API_KEY.Length)" } else { "未设置" }
```

不要执行 `$env:DEEPSEEK_API_KEY`，避免密钥出现在终端截图或录屏中。`.gitignore` 已忽略 `.env`，但当前流程不需要创建 `.env` 文件。

### 首次小批量运行

先确认临时问题和 BGE 检索文件已经生成：

```powershell
Test-Path data/tmp/rag_smoke.jsonl
Test-Path outputs/retrieval_bge-small-zh_section.jsonl
```

两项都应输出 `True`。然后仅运行一道 RAG 问题：

```powershell
python -I src/rag/generate.py `
  --queries data/tmp/rag_smoke.jsonl `
  --retrieval-file outputs/retrieval_bge-small-zh_section.jsonl `
  --systems rag `
  --top-k 5 `
  --limit 1
```

成功时会显示 `rag: 1/1 ... api`，并生成 `outputs/answers_rag.jsonl`。查看结果：

```powershell
Get-Content outputs/answers_rag.jsonl -Encoding utf8 -TotalCount 1
```

应包含 `answer`、`citations`、`latency_ms`、`tokens`、`citation_check` 和 `cached`。非拒答回答应有形如 `[section-0001-001]` 的引用，且 `citation_check.valid` 应为 `true`。

再次执行相同命令时，控制台应显示 `cache`，表示复用了 `data/cache/llm_responses.jsonl`，不会重复请求和计费。缓存保留首次真实 API 延迟和 token 数。

### 批量运行

一道题成功后再运行 20 道临时题：

```powershell
python -I src/rag/generate.py `
  --queries data/tmp/rag_smoke.jsonl `
  --retrieval-file outputs/retrieval_bge-small-zh_section.jsonl `
  --systems llm-norag rag rag-norefuse `
  --top-k 5
```

默认生成 `answers_llm-norag.jsonl`、`answers_rag.jsonl` 和 `answers_rag-norefuse.jsonl`。这些临时题只验证流程，不作为报告最终数据。

### 正式 dev/test 运行

收到 `data/eval/dev.jsonl` 后，先生成 dev 检索结果并比较 top-k 和提示方案：

```powershell
python -I src/rag/run.py --queries data/eval/dev.jsonl --corpora section --k 10
python -I src/rag/generate.py --queries data/eval/dev.jsonl --systems llm-norag rag rag-norefuse --top-k 5
```

只在 dev 上选择参数。参数冻结后再把 `--queries` 改为 `data/eval/test.jsonl`，并为 test 生成对应检索文件，最终报告数字只使用 test。

### 可选覆盖配置

通常不需要设置以下变量；仅在服务端配置发生变化或需要做思考模式对比时使用：

```powershell
$env:RAG_API_BASE = "https://api.deepseek.com"
$env:RAG_MODEL = "deepseek-flash"
$env:RAG_THINKING = "disabled"   # 或 enabled
```

也可以使用命令行参数 `--api-base`、`--model`、`--thinking`。不同 API 地址、模型和思考模式使用不同缓存键，不会误用其他配置产生的回答。

### 常见错误

- `API key is required`：当前 PowerShell 未设置 `DEEPSEEK_API_KEY`。
- `LLM HTTP 401`：Key 无效、被撤销或复制时包含空格。
- `LLM HTTP 402`：账户余额或额度不足。
- `LLM HTTP 429`：请求频率或账户限额触发；稍后重试，已缓存的问题不会重复请求。
- `LLM HTTP 400`：模型名或请求参数与服务端不兼容；先确认使用默认 `deepseek-flash`。
- `LLM request failed`：网络、代理、防火墙或 DNS 问题。
- `retrieval file not found`：先运行 `src/rag/run.py` 生成 BGE 检索文件。
- `citation_check.valid=false`：回答没有引用、引用不存在或引用未包含在本题 top-k 中；属于需要分析的生成失败，不代表脚本崩溃。
- 输出显示 `cache`：正常，说明命中本地回答缓存；要重新请求必须更改模型/提示参数，或明确删除对应缓存后再运行。

单独运行某个方案：

```powershell
python -I src/rag/generate.py --systems rag --top-k 3
```

回答缓存位于 `data/cache/llm_responses.jsonl`。缓存键包含模型名、完整提示、温度和输出长度；中断后重跑不会重复请求已经完成的问题。

`citation_check` 检查引用是否存在、是否属于本题检索到的片段，并给出字符重合度诊断。字符重合度只用于定位可能的无依据回答，不替代最终人工或模型判定。

## 离线测试

```powershell
python -m unittest discover -s src/rag -p test_rag.py -v
```
