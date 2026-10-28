"""Blind stratified sampling, human agreement, and DEV-only calibration."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from common import read, write, save, indexed, digest, average


def select(rows, n, seed):
    if n < 1:
        raise ValueError('sample size must be positive')
    if len(rows) < n:
        raise ValueError(f'Need {n} actual answers, only {len(rows)} available')
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r['system'], r['type'], r['qid'])):
        groups[(row['system'], row['type'])].append(row)
    allocation = {k: n * len(v) // len(rows) for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(n * len(groups[k]) % len(rows)), k))
    for key in order[:n - sum(allocation.values())]:
        allocation[key] += 1
    chosen = []
    for key in sorted(groups):
        pool = groups[key][:]; rng.shuffle(pool); chosen.extend(pool[:allocation[key]])
    rng.shuffle(chosen)
    return chosen


def sample(results, out, n=50, seed=42):
    results, out = Path(results), Path(out)
    manifest = json.loads((results / 'metrics.json').read_text(encoding='utf-8'))
    questions = indexed(read(manifest['questions']))
    if digest(manifest['questions']) != manifest['questions_sha256']:
        raise ValueError('questions changed since evaluation')
    scores = read(results / 'answer_scores.jsonl')
    answers = {}
    for path, hash_value in manifest['outputs'].items():
        if Path(path).name.startswith('answers_'):
            if digest(path) != hash_value:
                raise ValueError('outputs changed since evaluation')
            for row in read(path):
                answers[(row['system'], row['qid'])] = row
    chosen = select(scores, n, seed)
    if out.exists() and any(out.iterdir()):
        raise ValueError('sample folder nonempty; refusing to overwrite human work')
    out.mkdir(parents=True, exist_ok=True)
    blind, key = [], []
    for i, score in enumerate(chosen, 1):
        q = questions[score['qid']]; row = answers[(score['system'], score['qid'])]
        sample_id = f'H{i:03d}'
        blind.append({'sample_id': sample_id, 'question': q['question'], 'answer': row['answer'],
                      'gold_answer': q['answer'], 'gold': q['gold'], 'citations': row['citations'],
                      'human_correct': None, 'refusal_ok': None, 'citation_ok': None, 'reason': '', 'reviewer': ''})
        key.append({'sample_id': sample_id, **score})
    write(out / 'blind_review.jsonl', blind); write(out / 'PRIVATE_auto_key.jsonl', key)
    save(out / 'sample_manifest.json', {'split': manifest['split'], 'n': n, 'seed': seed,
          'strata': {str(k): sum((r['system'], r['type']) == k for r in chosen) for k in sorted({(r['system'], r['type']) for r in chosen})},
          'metrics_sha256': digest(results / 'metrics.json'), 'config_sha256': manifest['config_sha256'],
          'blind_sha256': digest(out / 'blind_review.jsonl'), 'key_sha256': digest(out / 'PRIVATE_auto_key.jsonl'),
          'threshold_status': manifest['status']})
    print('Created blind review; do not show PRIVATE_auto_key.jsonl to reviewers.')


def reviewed(labels_path, key_path):
    labels, key = indexed(read(labels_path), 'sample_id'), indexed(read(key_path), 'sample_id')
    if set(labels) != set(key):
        raise ValueError('sample_id set mismatch')
    complete = []
    for sid, row in labels.items():
        label = row.get('human_correct')
        if label is None:
            continue
        if not isinstance(label, bool) or not row.get('reviewer', '').strip() or not row.get('reason', '').strip():
            raise ValueError(f'{sid}: need boolean human_correct, reviewer and reason')
        complete.append((key[sid], label, row['reason']))
    return labels, key, complete


def agreement(labels_path, key_path, out):
    labels, key, complete = reviewed(labels_path, key_path)
    tp = sum(k['auto_correct'] and y for k, y, _ in complete)
    tn = sum(not k['auto_correct'] and not y for k, y, _ in complete)
    fp = sum(k['auto_correct'] and not y for k, y, _ in complete)
    fn = sum(not k['auto_correct'] and y for k, y, _ in complete)
    n = len(complete); po = (tp + tn) / n if n else None
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2 if n else None
    result = {'sample_n': len(key), 'completed_n': n, 'missing_n': len(key)-n,
              'status': 'complete' if n == len(key) else 'INCOMPLETE: not final agreement',
              'agreement': po, 'cohen_kappa': (po-pe)/(1-pe) if pe is not None and pe != 1 else None,
              'confusion': {'auto1_human1': tp, 'auto0_human0': tn, 'auto1_human0': fp, 'auto0_human1': fn},
              'labels_sha256': digest(labels_path), 'key_sha256': digest(key_path),
              'mismatches': [{'qid': k['qid'], 'system': k['system'], 'auto_correct': k['auto_correct'],
                              'human_correct': y, 'reason': reason} for k, y, reason in complete if k['auto_correct'] != y],
              'by_system': {s: {'n': sum(k['system'] == s for k, y, _ in complete),
                               'agreement': average(k['auto_correct'] == y for k, y, _ in complete if k['system'] == s)}
                            for s in sorted({k['system'] for k in key.values()})}}
    save(out, result); print(f'Human labels: {n}/{len(key)}; agreement={po}')
    return result


def calibrate(labels, key, sample_manifest, config, out):
    manifest = json.loads(Path(sample_manifest).read_text(encoding='utf-8'))
    if manifest['split'] != 'dev':
        raise ValueError('Forbidden: calibrating threshold from test labels')
    if digest(key) != manifest['key_sha256']:
        raise ValueError('key differs from dev sample manifest')
    _, keys, complete = reviewed(labels, key)
    if len(complete) != len(keys):
        raise ValueError('complete all selected dev labels before calibration')
    usable = [(k, y) for k, y, _ in complete if not k['refusal_expected']]
    if not usable or len({y for _, y in usable}) < 2:
        raise ValueError('need both correct and incorrect answerable dev labels')
    candidates = [(t / 100, average((not k['refused'] and k['char_f1'] >= t/100) == y for k, y in usable)) for t in range(1, 101)]
    threshold, score = max(candidates, key=lambda pair: (pair[1], -abs(pair[0]-.5), pair[0]))
    obj = json.loads(Path(config).read_text(encoding='utf-8'))
    obj.update({'char_f1_threshold': threshold, 'calibrated': True, 'calibration_split': 'dev',
                'calibration_n': len(usable), 'dev_agreement': score, 'labels_sha256': digest(labels),
                'dev_sample_manifest_sha256': digest(sample_manifest), 'note': 'Frozen from human DEV labels. Do not tune on test.'})
    save(out, obj); print('Calibrated dev threshold:', threshold)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('sample'); s.add_argument('--results', required=True); s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=50); s.add_argument('--seed', type=int, default=42)
    g = sub.add_parser('agreement'); g.add_argument('--labels', required=True); g.add_argument('--key', required=True); g.add_argument('--out', required=True)
    c = sub.add_parser('calibrate')
    for field in ('labels', 'key', 'sample-manifest', 'config', 'out'):
        c.add_argument('--' + field, required=True)
    a = p.parse_args()
    if a.command == 'sample': sample(a.results, a.out, a.n, a.seed)
    elif a.command == 'agreement': agreement(a.labels, a.key, a.out)
    else: calibrate(a.labels, a.key, a.sample_manifest, a.config, a.out)
