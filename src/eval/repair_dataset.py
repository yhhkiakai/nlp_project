"""Deduplicate and regroup existing reviewed questions; never invent new questions."""
import argparse
import collections
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def fact_keys(row):
    # Conservative: same drug/section belongs to one split even when excerpts differ.
    return {(g['drug'].strip(), g['section'].strip()) for g in row.get('gold', [])}


def repair(rows, dev_n=50, seed=42):
    rows = sorted(rows, key=lambda r: r['qid'])
    seen = {}; kept = []; removed = []
    for row in rows:
        key = normalized(row['question'])
        if key in seen:
            first = seen[key]
            if (fact_keys(first), first.get('answer')) != (fact_keys(row), row.get('answer')):
                raise ValueError('Duplicate question with inconsistent gold: ' + row['qid'])
            removed.append({'removed_qid': row['qid'], 'retained_qid': first['qid'],
                            'question': row['question'], 'reason': 'normalized_question_duplicate'})
        else:
            seen[key] = row; kept.append(dict(row))
    parents = list(range(len(kept)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    def union(a, b):
        parents[root(b)] = root(a)
    facts = {}; old_groups = {}
    for i, row in enumerate(kept):
        gid = row.get('group_id')
        if gid:
            if gid in old_groups: union(i, old_groups[gid])
            else: old_groups[gid] = i
        for fact in fact_keys(row):
            if fact in facts: union(i, facts[fact])
            else: facts[fact] = i
    groups = collections.defaultdict(list)
    for i, row in enumerate(kept): groups[root(i)].append(row)
    items = sorted(groups.values(), key=lambda g: min(r['qid'] for r in g))
    for group in items:
        gid = 'fact-' + hashlib.sha256('|'.join(sorted(r['qid'] for r in group)).encode()).hexdigest()[:12]
        for row in group: row['group_id'] = gid
    types = sorted({r['type'] for r in kept})
    totals = collections.Counter(r['type'] for r in kept)
    target = {t: dev_n * totals[t] / len(kept) for t in types}
    random.Random(seed).shuffle(items)
    # Exact grouped size via subset-sum; among competing states prefer type balance.
    states = {0: ([], collections.Counter())}
    def cost(counts): return sum((counts[t] - target[t]) ** 2 for t in types)
    for index, group in enumerate(items):
        addition = collections.Counter(r['type'] for r in group)
        for size, (chosen, counts) in sorted(list(states.items()), reverse=True):
            new_size = size + len(group)
            if new_size > dev_n: continue
            candidate = (chosen + [index], counts + addition)
            if new_size not in states or cost(candidate[1]) < cost(states[new_size][1]):
                states[new_size] = candidate
    if dev_n not in states: raise ValueError('Requested dev size impossible without splitting fact groups')
    selected = set(states[dev_n][0])
    dev = [r for i, group in enumerate(items) if i in selected for r in group]
    test = [r for i, group in enumerate(items) if i not in selected for r in group]
    for split in [dev, test]: split.sort(key=lambda r: r['qid'])
    assert not {normalized(r['question']) for r in dev} & {normalized(r['question']) for r in test}
    assert not {r['group_id'] for r in dev} & {r['group_id'] for r in test}
    assert not set().union(*(fact_keys(r) for r in dev)) & set().union(*(fact_keys(r) for r in test))
    report = {'seed': seed, 'input_n': len(rows), 'retained_n': len(kept),
              'removed_n': len(removed), 'removed': removed, 'dev_n': len(dev), 'test_n': len(test),
              'dev_types': dict(collections.Counter(r['type'] for r in dev)),
              'test_types': dict(collections.Counter(r['type'] for r in test)),
              'checks': {'question_overlap': 0, 'group_overlap': 0, 'drug_section_overlap': 0},
              'grouping': 'connected components of shared previous group or drug+section; cross questions join all facts',
              'sampling': 'grouped subset-sum, exact dev size, heuristic type balance; seed=42',
              'scope': 'Existing question wording/gold/answers unchanged; no new medical content review',
              'shortfall_to_200': 200 - len(kept)}
    return dev, test, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--dev-n', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    raw = args.input.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    dev, test, report = repair(rows, args.dev_n, args.seed)
    report['source_sha256'] = hashlib.sha256(raw).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Content-addressed original backup retained before updating split files.
    backup = args.output_dir / ('before_repair_' + report['source_sha256'][:12] + '.jsonl')
    if not backup.exists(): backup.write_bytes(raw)
    for name, records in [('dev.jsonl', dev), ('test.jsonl', test), ('all_deduplicated.jsonl', sorted(dev + test, key=lambda r: r['qid']))]:
        (args.output_dir / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    (args.output_dir / 'dedup_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'removed'}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
