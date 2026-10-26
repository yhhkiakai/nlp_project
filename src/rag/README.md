# RAG 模块

本目录目前实现方面二的 BGE 向量检索。大模型服务、提示模板、答案缓存和引用校验暂留空，待确定模型服务后再接入。检索输出遵循 `docs/分工.md` 的 JSONL 字段。

## 配置

在项目依赖环境中安装根目录 `requirements.txt`。首次运行会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5` 权重；可通过 `--device` 指定 `cpu`、`cuda` 或 `mps`，也可用 `RAG_EMBEDDING_DEVICE` 设置默认设备。可用 `RAG_EMBEDDING_REVISION` 固定模型 revision。权重和向量缓存都保存在忽略跟踪的 `data/` 下。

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

## 离线测试

```powershell
python -m unittest discover -s src/rag -p test_rag.py -v
```
