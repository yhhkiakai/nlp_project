"""Version 3: contract metrics; corpus matching removes whitespace ONLY."""
import re
import unicodedata
from collections import Counter
from common import average

VERSION = 'eval-v3.1'
KS = (1, 3, 5, 10)


def compact(text):
    return re.sub(r'\s+', '', text or '')


def normalize(text):
    # Contract removes punctuation and whitespace, not mathematical/unit symbols.
    return ''.join(c.lower() for c in (text or '')
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def strip_citations(text, citations):
    # Only remove exact structured citation markers, never arbitrary [content].
    for cid in citations:
        text = text.replace('[' + cid + ']', '')
    return text


def char_f1(prediction, reference):
    a, b = Counter(normalize(prediction)), Counter(normalize(reference))
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb:
        return float(na == nb)
    return 2 * sum((a & b).values()) / (na + nb)


def gold_hit(chunk, gold):
    if chunk.get('drug') != gold['drug']:
        return False
    if chunk.get('section') is not None:
        return chunk['section'] == gold['section']
    evidence = compact(gold['evidence'])[:15]
    return bool(evidence) and evidence in compact(chunk['text'])


def retrieval_score(question, row, chunks):
    gold = question['gold']
    if not gold:
        return None
    hits = sorted(row['hits'], key=lambda h: h['rank'])
    found = [chunks[h['chunk_id']] for h in hits]
    scores = {f'recall@{k}': sum(any(gold_hit(c, g) for c in found[:k]) for g in gold) / len(gold)
              for k in KS}
    flags = [any(gold_hit(c, g) for g in gold) for c in found]
    scores['mrr'] = next((1 / (i + 1) for i, flag in enumerate(flags) if flag), 0.0)
    for k in KS:
        scores[f'mrr@{k}'] = next((1 / (i + 1) for i, flag in enumerate(flags[:k]) if flag), 0.0)
    return scores


def answer_score(question, row, chunks, threshold):
    expected = not question['gold']
    refused = row['refused']  # Producer contract: do not guess from keywords.
    f1 = None if expected else char_f1(strip_citations(row['answer'], row['citations']), question['answer'])
    citations = row['citations']
    flags = [cid in chunks and any(gold_hit(chunks[cid], g) for g in question['gold']) for cid in citations]
    # Primary: per-answer, all cited chunks exist AND hit at least one gold.
    citation_correct = bool(flags) and all(flags)
    return {'qid': question['qid'], 'type': question['type'], 'system': row['system'],
            'refusal_expected': expected, 'refused': refused, 'char_f1': f1,
            'auto_correct': refused if expected else (not refused and f1 >= threshold),
            'citation_correct': citation_correct, 'citation_hits': sum(flags),
            'citation_count': len(flags), 'latency_ms': row.get('latency_ms'),
            'tokens': row.get('tokens'), 'cached': row.get('cached', False)}


def aggregate_answers(rows, llm_systems):
    answerable = [r for r in rows if not r['refusal_expected']]
    refusal = [r for r in rows if r['refusal_expected']]
    llm = rows[0]['system'] in llm_systems
    citation_rows = [r for r in rows if not r['refusal_expected'] and not r['refused']]
    total_citations = sum(r['citation_count'] for r in citation_rows)
    latency = sorted(r['latency_ms'] for r in rows if isinstance(r['latency_ms'], (int, float)))
    return {'n': len(rows), 'answerable_n': len(answerable), 'refusal_n': len(refusal),
            'answerable_accuracy': average(r['auto_correct'] for r in answerable),
            'mean_char_f1': average(r['char_f1'] for r in answerable),
            'refusal_rate': average(r['refused'] for r in refusal),
            'false_refusal_rate': average(r['refused'] for r in answerable),
            'citation_denominator_n': len(citation_rows) if llm else None,
            'citation_accuracy': average(r['citation_correct'] for r in citation_rows) if llm else None,
            'citation_precision': sum(r['citation_hits'] for r in citation_rows) / total_citations if llm and total_citations else None,
            'latency_mean_ms': average(latency),
            'latency_p95_ms': latency[min(len(latency)-1, int(.95 * len(latency)))] if latency else None,
            'prompt_tokens': sum((r['tokens'] or {}).get('prompt', 0) or 0 for r in rows),
            'completion_tokens': sum((r['tokens'] or {}).get('completion', 0) or 0 for r in rows),
            'cached_n': sum(bool(r['cached']) for r in rows)}
