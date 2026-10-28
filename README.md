# 方面三：评测成果提交

负责人：祝一凡。本目录仅提交方面三成果，不包含方面一、二的源代码或依赖文件，不冒认组员贡献。

## 包含内容

- `src/eval/`：指标、评测、题集审计、人工抽样、一致率、dev校准、自动汇总及测试。
- `data/eval/`：200题、dev50/test150、标注、来源及机器审计；seed42。
- `run.py`：方面三编写的一键编排入口。
- `config/`：评测配置及dev校准后的冻结阈值0.21。
- `outputs/{dev,test}/`：真实实验输出，作为评测输入及复核附件；来自方面一二系统，不计作方面三算法实现。
- `results/`：逐题分数、CSV、SVG、自动报告、50条test评分与确认记录。一致率78%，κ=0.4444。
- `logs/`：已有运行记录，包含调用组员模块的日志，但不含其源代码。
- `docs/成果汇总_提交版.md`：⑤评估、⑥实际失败样例、⑦方面三AI声明及待补项。

## 使用方式

本包是团队项目的评测增量，不是独立的全系统项目。合并至团队仓库根目录后，由方面一提供`src/corpus/`、`src/baseline/`及合法构建的`data/corpus/`，方面二提供`src/rag/`及模型/API环境。

评测模块只需Python标准库。已有三种语料和outputs时，在项目根目录执行：

```powershell
python run.py --mode evaluate --split test --outputs outputs/test --config config/eval_frozen.json
python src/eval/human_sample.py agreement --labels results/human_test_all/blind_review.jsonl --key results/human_test_all/PRIVATE_auto_key.jsonl --out results/test/human_agreement.json
python src/eval/summary.py --results results/test
```

无需重新调用付费API。输出位于`results/test/`，日志在`logs/`。只有合并组员代码并配置依赖后，`baseline/full`模式才能运行；完整full链路为本地BGE与远程DeepSeek，需显式`--allow-paid-api`。

离线评测/题集测试：

```powershell
python -m unittest discover -s src/eval -p "test_*.py" -v
```

