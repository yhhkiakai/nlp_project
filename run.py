"""One command orchestration. No paid/network LLM calls without explicit flag."""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['evaluate', 'baseline', 'full'], default='evaluate')
    p.add_argument('--split', choices=['dev', 'test'], default='test')
    p.add_argument('--ocr', help='existing OCR JSONL; full/baseline mode rebuild corpus from it')
    p.add_argument('--corpus-dir', default='data/corpus'); p.add_argument('--outputs')
    p.add_argument('--results'); p.add_argument('--config', default='config/eval.json')
    p.add_argument('--allow-paid-api', action='store_true')
    p.add_argument('--top-k', type=int, default=5); p.add_argument('--min-score', type=float, default=8.0)
    p.add_argument('--embedding-model', default='BAAI/bge-small-zh-v1.5')
    a = p.parse_args()
    if a.mode == 'full' and not a.allow_paid_api:
        p.error('full invokes external model API; requires --allow-paid-api and configured key. Local baseline: --mode baseline')
    if not 1 <= a.top_k <= 10:
        p.error('--top-k must be 1..10')
    os.chdir(ROOT)
    outputs = a.outputs or f'outputs/{a.split}'
    results = a.results or f'results/{a.split}'
    queries = f'data/eval/{a.split}.jsonl'
    logs = ROOT / 'logs'; logs.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')
    logfile = logs / f'{stamp}_{a.mode}_{a.split}.log'
    record = {'args': vars(a), 'python': sys.version, 'status': 'running', 'commands': []}
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONHASHSEED='42')
    with logfile.open('w', encoding='utf-8') as log:
        def step(script, *args):
            cmd = [sys.executable, '-u', script, *map(str, args)]
            record['commands'].append(cmd)
            print('Running:', script, flush=True); log.write(json.dumps(cmd, ensure_ascii=False)+'\n'); log.flush()
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, encoding='utf-8', errors='replace')
            for line in process.stdout:
                log.write(line); log.flush(); print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError(f'{script} failed; see {logfile}')
        try:
            if a.mode != 'evaluate':
                if a.ocr:
                    step('src/corpus/clean.py', '--ocr', a.ocr, '--out', f'{a.corpus_dir}/paragraphs.jsonl')
                    step('src/corpus/segment.py', '--paras', f'{a.corpus_dir}/paragraphs.jsonl', '--out', f'{a.corpus_dir}/entries.jsonl')
                    step('src/corpus/chunk.py', '--entries', f'{a.corpus_dir}/entries.jsonl', '--out-dir', a.corpus_dir)
                    step('src/corpus/stats.py', '--dir', a.corpus_dir)
            step('src/eval/audit.py', '--corpus-dir', a.corpus_dir, '--out', f'{results}/dataset_audit.json')
            if a.mode != 'evaluate':
                step('src/baseline/run.py', '--queries', queries, '--corpus-dir', a.corpus_dir, '--out-dir', outputs, '--k', 10, '--min-score', a.min_score)
            if a.mode == 'full':
                step('src/rag/run.py', '--queries', queries, '--corpus-dir', a.corpus_dir, '--out-dir', outputs, '--k', 10,
                     '--device', 'cpu', '--embedding-model', a.embedding_model)
                step('src/rag/generate.py', '--queries', queries, '--corpus-dir', a.corpus_dir, '--out-dir', outputs,
                     '--retrieval-file', f'{outputs}/retrieval_bge-small-zh_section.jsonl', '--top-k', a.top_k)
            step('src/eval/evaluate.py', '--questions', queries, '--split', a.split, '--corpus-dir', a.corpus_dir,
                 '--outputs', outputs, '--result-dir', results, '--config', a.config)
            step('src/eval/summary.py', '--results', results)
            record['status'] = 'success'
        except Exception as exc:
            record['status'] = 'failed'; record['error'] = str(exc); raise
        finally:
            logfile.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            print('Log:', logfile)


if __name__ == '__main__':
    main()
