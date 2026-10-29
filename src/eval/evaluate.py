"""Evaluate every matching output; reject missing, duplicate or foreign qids."""
import argparse
import json
from pathlib import Path
from common import read, write, save, indexed, digest, average
from metrics import VERSION, KS, retrieval_score, answer_score, aggregate_answers


def validate_coverage(rows, questions, path):
    indexed(rows)
    actual, expected = {r['qid'] for r in rows}, set(questions)
    if actual != expected:
        raise ValueError(f'{path}: missing={sorted(expected-actual)[:8]}, unknown={sorted(actual-expected)[:8]}')


def portable(path):
    """Path relative to the working directory, so results do not record the user's machine paths."""
    path = Path(path).resolve()
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def evaluate(questions_path, corpus_dir, outputs, result_dir, config_path, split='test'):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    threshold = config['char_f1_threshold']
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0, 1]')
    if config.get('calibrated') and config.get('calibration_split') != 'dev':
        raise ValueError('calibration must use dev only')
    questions = indexed(read(questions_path)); output_dir = Path(outputs); result_dir = Path(result_dir)
    corpora = {s: indexed(read(Path(corpus_dir) / f'corpus_{s}.jsonl'), 'chunk_id') for s in ('entry', 'section', 'fixed')}
    all_chunks = {}
    for chunks in corpora.values():
        if set(all_chunks) & set(chunks):
            raise ValueError('duplicate chunk id across strategies')
        all_chunks.update(chunks)
    paths = sorted(output_dir.glob('retrieval_*.jsonl')) + sorted(output_dir.glob('answers_*.jsonl'))
    if not paths:
        raise ValueError(f'No system outputs in {output_dir}; run systems or request their actual output files')
    metrics, answer_rows, retrieval_rows = [], [], []
    seen = set()
    for path in paths:
        rows = read(path); validate_coverage(rows, questions, path)
        if path.name.startswith('retrieval_'):
            identities = {(r['retriever'], r['corpus']) for r in rows}
            if len(identities) != 1:
                raise ValueError(f'{path}: mixed retriever/corpus')
            retriever, corpus = next(iter(identities)); identity = ('retrieval', retriever, corpus)
            chunks = corpora[corpus]; scored = []
            for row in rows:
                ranks = [h['rank'] for h in row['hits']]
                if len(ranks) != len(set(ranks)) or sorted(ranks) != list(range(1, len(ranks)+1)):
                    raise ValueError(f'{path}: invalid ranks for {row["qid"]}')
                ids = [h['chunk_id'] for h in row['hits']]
                if len(ids) != len(set(ids)) or not set(ids) <= set(chunks):
                    raise ValueError(f'{path}: repeated/unknown chunk or wrong corpus')
                score = retrieval_score(questions[row['qid']], row, chunks)
                if score is not None:
                    scored.append({'qid': row['qid'], 'type': questions[row['qid']]['type'], **score})
            for q in scored:
                retrieval_rows.append({'file': path.name, 'retriever': retriever, 'corpus': corpus, **q})
            for category in ['ALL'] + sorted({q['type'] for q in scored}):
                subset = [q for q in scored if category == 'ALL' or q['type'] == category]
                metrics.append({'kind': 'retrieval', 'file': path.name, 'system': retriever, 'corpus': corpus, 'type': category,
                                'n': len(subset), **{key: average(q[key] for q in subset) for key in ['mrr'] + [f'{m}@{k}' for m in ('recall', 'mrr') for k in KS]}})
        else:
            systems = {r['system'] for r in rows}
            if len(systems) != 1:
                raise ValueError(f'{path}: mixed systems')
            system = next(iter(systems)); identity = ('answer', system)
            for row in rows:
                if not isinstance(row.get('refused'), bool) or not isinstance(row.get('answer'), str):
                    raise ValueError(f'{path}: require boolean refused and string answer')
                if not isinstance(row.get('citations'), list) or not all(isinstance(x, str) for x in row['citations']):
                    raise ValueError(f'{path}: citations must be string list')
            scored = [answer_score(questions[r['qid']], r, all_chunks, threshold) for r in rows]
            answer_rows.extend({'file': path.name, **s} for s in scored)
            for category in ['ALL'] + sorted({q['type'] for q in scored}):
                subset = [q for q in scored if category == 'ALL' or q['type'] == category]
                metrics.append({'kind': 'answer', 'file': path.name, 'system': system, 'type': category,
                                **aggregate_answers(subset, config['llm_systems'])})
        if identity in seen:
            raise ValueError(f'duplicate system/strategy in multiple files: {identity}')
        seen.add(identity)
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'version': VERSION, 'split': split, 'threshold': threshold,
                'status': 'calibrated' if config.get('calibrated') else 'PROVISIONAL: threshold not calibrated on dev',
                'questions': portable(questions_path), 'questions_sha256': digest(questions_path),
                'config': config, 'config_sha256': digest(config_path),
                'corpora': {s: digest(Path(corpus_dir) / f'corpus_{s}.jsonl') for s in corpora},
                'outputs': {portable(p): digest(p) for p in paths}, 'metrics': metrics}
    write(result_dir / 'answer_scores.jsonl', answer_rows); write(result_dir / 'retrieval_scores.jsonl', retrieval_rows)
    save(result_dir / 'metrics.json', manifest)
    print(f'Evaluated {len(paths)} files / {len(questions)} questions: {manifest["status"]}')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--questions', default='data/eval/test.jsonl'); p.add_argument('--split', choices=['dev', 'test'], default='test')
    p.add_argument('--corpus-dir', default='data/corpus'); p.add_argument('--outputs', default='outputs/test')
    p.add_argument('--result-dir', default='results/test'); p.add_argument('--config', default='config/eval.json')
    a = p.parse_args(); evaluate(a.questions, a.corpus_dir, a.outputs, a.result_dir, a.config, a.split)
