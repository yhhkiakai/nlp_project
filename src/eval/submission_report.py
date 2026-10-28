"""Generate submission snapshot from real metrics and confirmed review records."""
import json
from pathlib import Path
from common import read, save


def main():
    root = Path(__file__).resolve().parents[2]
    results = root/'results/test'
    m = json.loads((results/'metrics.json').read_text(encoding='utf-8'))
    h = json.loads((results/'human_agreement.json').read_text(encoding='utf-8'))
    audit = json.loads((results/'dataset_audit.json').read_text(encoding='utf-8'))
    confirmed = json.loads((root/'results/human_test_all/review_confirmation.json').read_text(encoding='utf-8'))
    rows = [r for r in m['metrics'] if r['type']=='ALL']
    fmt = lambda v: 'NA' if v is None else f'{v:.4f}'
    lines = ['# 方面三成果汇总（当前提交版）', '', '负责人：祝一凡。项目：基于《中国药典》2025年版一部药材和饮片的RAG问答。',
             '这是当前真实实验及代码归档；待审核项见末尾，不将机器检查当作真人审核。', '',
             '## ⑤评估', '',
             '200题，dev50/test150，seed42；exact60、alias30、colloquial50、cross20、unanswerable20、out_of_scope20。gold标药名、小节、原文，不标chunk ID；无重复及事实跨集泄漏的机器检查通过。',
             'alias采用拼音，不代表已覆盖中文别名鲁棒性；OCR医学字形及不可答边界需方面一复核。',
             f'正式test输出{len(m["outputs"])}个文件，每个150题；检索指标只对120道可答题，答案指标覆盖全部150题。',
             f'字符F1阈值为{m["threshold"]}，来自40条可答dev标签（dev抽样共50条）。该校准当时只有规则系统，阈值对其他模型的可迁移性有限，test不再反调。',
             '检索按约定的drug+section或evidence前15字判断，entry/fixed仅去空白；Recall按gold比例计分，跨条目半命中0.5。',
             '答案以去标点空白、剔除结构化引用后的字符F1判定，还需未拒答；拒答标志由生成模块提供。',
             '引用准确率仅对大模型可答且未拒答回答计算，所有引用都存在并各命中gold才算正确，无引用失败；同时提供逐引用precision。不保证跨条目完整覆盖或语义蕴含。', '',
             '| 检索器 | 切块 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['kind']=='retrieval':
            lines.append('| '+ ' | '.join([r['system'],r['corpus']]+[fmt(r[f'recall@{k}']) for k in (1,3,5,10)]+[fmt(r['mrr'])])+' |')
    lines += ['', '| 系统 | 可答正确率 | 拒答率 | 误拒率 | 引用准确率 |', '| --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['kind']=='answer':
            lines.append('| '+' | '.join([r['system']]+[fmt(r[k]) for k in ('answerable_accuracy','refusal_rate','false_refusal_rate','citation_accuracy')])+' |')
    lines += ['', '以上正确率是自动指标，不能据此直接认定规则方案在语义质量上优于大模型；短原文抽取与较低阈值会影响比较。',
              '逐题分数见results/test/answer_scores.jsonl和retrieval_scores.jsonl；图见answer_accuracy.svg、retrieval_recall5.svg。', '',
              '### 人工抽样审计', '',
              f'从test实际答案按系统×题型比例、seed42抽50条，完成{h["completed_n"]}条；初稿由AI辅助，祝一凡逐条复核确认，不是独立无辅助盲评。',
              f'一致率{h["agreement"]:.0%}，Cohen κ={h["cohen_kappa"]:.4f}；自动对且人工对31，自动错且人工错8，自动对且人工错7，自动错且人工对4。该一致率不是系统正确率。', '',
              '| 系统 | 抽样数 | 一致率 |','| --- | ---: | ---: |']
    for s,v in h['by_system'].items(): lines.append(f'| {s} | {v["n"]} | {v["agreement"]:.2%} |')
    lines += ['', '各系统样本量仅12～14，不能用一致率直接排名模型。人工理由包含就医引导和依据完整性，而自动拒答/F1口径更窄，分歧同时反映判分目标差异。', '',
              '## ⑥错误分析汇总', '',
              '下面样例由实际test输出和已确认人工分歧自动关联生成，不是构造实验。', '']
    questions={q['qid']:q for q in read(root/'data/eval/test.jsonl')}
    answers={}
    for path in (root/'outputs/test').glob('answers_*.jsonl'):
        for a in read(path): answers[(a['system'],a['qid'])]=a
    for system,qid in [('llm-norag','v2-q182'),('llm-norag','v2-q120'),('rule','v2-q198')]:
        failure=next(x for x in h['mismatches'] if x['system']==system and x['qid']==qid)
        q=questions[qid]; a=answers[(system,qid)]
        lines += [f'### {system} / {qid}', '', '问题：'+q['question'], '',
                  '系统回答：'+a['answer'], '', '标准答案：'+str(q['answer']), '',
                  f'自动正确={failure["auto_correct"]}；人工正确={failure["human_correct"]}。', '',
                  '复核理由：'+failure['reason'], '']
    lines += ['局限：拒答识别可能漏掉真实拒绝表达；字符重叠可能容忍关键错误和未支持扩展；小节命中不区分药材/饮片；gold的交叉指代如“同干姜”对字符F1不公平。保留原指标作为冻结结果，不用test反馈重调。',
              '方面一的OCR/切块及分词/别名失败案例、方面二的幻觉/引用案例仍需各负责人给出原始来源和最终解释后整合。', '',
              '## ⑦AI使用声明', '',
              '方面三（祝一凡）：AI辅助题目候选、评测与汇总代码、回归测试、报告及人工评分初稿；本人执行本地实验并逐题确认dev/test评分，密钥仅通过运行环境配置，未伪造模型输出。人工复核来源如实记录，AI初稿不冒称独立人工盲评。',
              '方面一：待本人提供使用工具、用途、程度和核验方式。方面二：待本人提供。不得由汇总者代签。', '',
              '## 实现、复现与未完成项', '',
              '已交付src/eval、run.py、config、README、dev/test题集、真实dev/test输出、逐题评分、CSV/SVG、日志和确认记录。方面一二源码保留原作者归属。',
              '完整full入口已经实现，但实际全模型实验为分步执行；基线与评测汇总有入口成功日志，不冒称full单命令已验收。',
              'summarize和本脚本由机器结果/输出直接生成报告；完整调用日志、账单费用和实际依赖锁文件尚未齐全。',
              f'审核状态：机器记录仍显示{audit["pending_review_n"]}题待方面一审核；需针对当前v2题集出具审核确认，不自动继承旧题审核。',
              '待完成：当前题集审核记录；方面一二声明和错误分析；干净环境复现；PDF合法来源细节；最后团队排版及签名。',
              '提交包不含原PDF、OCR、完整corpus、模型、响应缓存、密钥、虚拟环境。含药典摘录的题集和输出优先交课程私有仓库，公开前核验版权。', '']
    (root/'docs/成果汇总_提交版.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Generated docs/成果汇总_提交版.md from real artifacts')


if __name__=='__main__': main()
