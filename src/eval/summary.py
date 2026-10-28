"""Tables, SVG charts and draft report generated from machine artifacts only."""
import argparse
import csv
import html
import json
from pathlib import Path
from common import save


def chart(path, title, rows, field):
    valid = [r for r in rows if r.get(field) is not None]
    height = max(100, 70 + 34*len(valid))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="15" y="25" font-size="16">{html.escape(title)}</text>']
    for i, row in enumerate(valid):
        label = row['system'] + (' / ' + row['corpus'] if row.get('corpus') else '')
        y = 45 + i*34; value = row[field]
        parts.extend([f'<text x="10" y="{y+17}" font-size="12">{html.escape(label)}</text>',
                      f'<rect x="350" y="{y}" width="{500*value:.2f}" height="23" fill="#2879b9"/>',
                      f'<text x="{360+500*value:.2f}" y="{y+17}" font-size="12">{value:.3f}</text>'])
    parts.append('</svg>'); path.write_text('\n'.join(parts), encoding='utf-8')


def summarize(result_dir):
    folder = Path(result_dir); manifest = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    rows = manifest['metrics']; fields = sorted(set().union(*(r.keys() for r in rows)))
    with (folder / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    overall = [r for r in rows if r['type'] == 'ALL']
    chart(folder / 'retrieval_recall5.svg', f'{manifest["split"]}: Recall@5 — {manifest["status"]}', [r for r in overall if r['kind'] == 'retrieval'], 'recall@5')
    chart(folder / 'answer_accuracy.svg', f'{manifest["split"]}: answerable accuracy — {manifest["status"]}', [r for r in overall if r['kind'] == 'answer'], 'answerable_accuracy')
    lines = ['# ⑤评估（由脚本生成）', '', f'数据划分：{manifest["split"]}。状态：{manifest["status"]}。',
             f'题集 SHA-256：`{manifest["questions_sha256"]}`。字符F1阈值：{manifest["threshold"]}。',
             '仅 test 可用于最终报告；未完成 dev 人工校准时，正确率仅为暂定结果。', '',
             '| 类别 | 系统 | 切块 | N | Recall@5/可答正确率 | MRR/拒答率 |', '| --- | --- | --- | ---: | ---: | ---: |']
    for row in overall:
        a, b = (row['recall@5'], row['mrr']) if row['kind'] == 'retrieval' else (row['answerable_accuracy'], row['refusal_rate'])
        fmt = lambda x: 'NA' if x is None else f'{x:.4f}'
        lines.append(f'| {row["kind"]} | {row["system"]} | {row.get("corpus", "—")} | {row["n"]} | {fmt(a)} | {fmt(b)} |')
    lines += ['', '## ⑥错误分析', '', '逐题分数见 answer_scores.jsonl 和 retrieval_scores.jsonl。错误候选不是人工结论，需回查原文。',
              '评测口径偏差：药名与小节相同即算命中，不能区分药材/饮片；字符F1不能识别剂量反转、否定和同义改写。',
              '人工复核不一致样例需从 human_agreement.json 提取，未填写标签时不得编造一致率。', '', '## ⑦AI使用声明', '',
              '方面三使用AI辅助代码、测试、题目候选和报告草稿；真人审核及实验运行状态需如实披露。方面一、二声明由本人补充。']
    human = folder / 'human_agreement.json'
    if human.exists():
        result = json.loads(human.read_text(encoding='utf-8'))
        lines += ['', f'人工完成 {result["completed_n"]}/{result["sample_n"]}，一致率 {result["agreement"]}，状态 {result["status"]}。',
                  '以下自动/人工分歧来自实际填写记录：', json.dumps(result['mismatches'], ensure_ascii=False, indent=2)]
    (folder / '评估报告_自动生成.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Wrote CSV, SVG figures and generated report:', folder)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--results', default='results/test'); a = p.parse_args(); summarize(a.results)
