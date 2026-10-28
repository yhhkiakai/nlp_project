"""Audit frozen data; never repair or silently modify test questions."""
import argparse
import re
from collections import Counter
from pathlib import Path
from common import read, indexed, digest, save
from metrics import compact, normalize

EXPECTED = {'exact': 60, 'alias': 30, 'colloquial': 50, 'cross': 20, 'unanswerable': 20, 'out_of_scope': 20}


def audit(eval_dir, corpus_dir):
    eval_dir, corpus_dir = Path(eval_dir), Path(corpus_dir)
    splits = {s: read(eval_dir / f'{s}.jsonl') for s in ('dev', 'test')}
    sections = read(corpus_dir / 'corpus_section.jsonl')
    errors = []
    signatures = {}
    for split, rows in splits.items():
        indexed(rows)
        signatures[split] = {'qid': set(), 'question': set(), 'group': set(), 'fact': set()}
        for q in rows:
            sig = signatures[split]
            sig['qid'].add(q['qid']); sig['question'].add(normalize(q['question']))
            if q.get('group_id'):
                sig['group'].add(q['group_id'])
            if len(q['gold']) != (2 if q['type'] == 'cross' else 0 if q['type'] in ('unanswerable', 'out_of_scope') else 1):
                errors.append(f"{q['qid']}: gold count")
            if bool(q['gold']) != (q['answer'] is not None):
                errors.append(f"{q['qid']}: answer/gold mismatch")
            for g in q['gold']:
                sig['fact'].add((g['drug'], g['section']))
                matches = [c for c in sections if c['drug'] == g['drug'] and c['section'] == g['section']]
                bodies = [re.sub(r'^.*?【[^】]+】', '', c['text'], count=1) for c in matches]
                if not any(g['evidence'] in b and (len(g['evidence']) >= 15 or g['evidence'] == b) for b in bodies):
                    errors.append(f"{q['qid']}: evidence not verbatim/full short section")
                if g['drug'] == '山豆根':
                    errors.append(f"{q['qid']}: excluded drug")
    all_rows = splits['dev'] + splits['test']
    counts = Counter(q['type'] for q in all_rows)
    if counts != EXPECTED or len(splits['dev']) != 50 or len(splits['test']) != 150:
        errors.append('size/type distribution mismatch')
    for name in signatures['dev']:
        if signatures['dev'][name] & signatures['test'][name]:
            errors.append(f'cross-split overlap: {name}')
    if len({normalize(q['question']) for q in all_rows}) != len(all_rows):
        errors.append('duplicate normalized question')
    drugs = Counter(g['drug'] for q in all_rows for g in q['gold'])
    if any(n > 3 for n in drugs.values()):
        errors.append('drug frequency exceeds 3')
    technical = sum(any(g['section'] in ('检查', '含量测定', '鉴别') for g in q['gold']) for q in all_rows)
    if technical > .2 * len(all_rows):
        errors.append('technical fraction exceeds 20%')
    return {'errors': errors, 'counts': dict(counts), 'splits': {s: dict(Counter(q['type'] for q in rows)) for s, rows in splits.items()},
            'pending_review_n': sum('待' in q.get('review_status', '') for q in all_rows),
            'note': '机器检查不替代方面一逐题审核，不可答语义、个人建议和OCR需人工核验。',
            'hashes': {str(p): digest(p) for p in [eval_dir / 'dev.jsonl', eval_dir / 'test.jsonl', corpus_dir / 'corpus_section.jsonl']}}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--eval-dir', default='data/eval'); p.add_argument('--corpus-dir', default='data/corpus')
    p.add_argument('--out', default='results/dataset_audit.json')
    a = p.parse_args(); result = audit(a.eval_dir, a.corpus_dir); save(a.out, result)
    if result['errors']:
        raise SystemExit(str(result['errors']))
    print('Dataset machine checks passed; pending human review:', result['pending_review_n'])
