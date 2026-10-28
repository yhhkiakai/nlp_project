"""Synthetic unit fixtures, NOT project experimental results."""
import json
import tempfile
import unittest
from pathlib import Path
from common import read, write, save
from metrics import char_f1, gold_hit, retrieval_score, answer_score, aggregate_answers
from evaluate import evaluate, validate_coverage
from human_sample import select, agreement, sample, calibrate
from summary import summarize


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.gold = {'drug': '甲', 'section': '贮藏', 'evidence': '置阴凉干燥处。'}
        self.chunk = {'chunk_id': 'section-1', 'text': '甲【贮藏】置阴凉干燥处。', **self.gold}
        self.q = {'qid': 'q1', 'type': 'exact', 'question': '甲如何贮藏？', 'gold': [self.gold], 'answer': '置阴凉干燥处。'}
        self.row = {'qid': 'q1', 'system': 'rag', 'answer': '置阴凉干燥处。[section-1]', 'refused': False, 'citations': ['section-1']}

    def test_f1_multiset_and_negation_bias(self):
        self.assertAlmostEqual(char_f1('甲甲乙', '甲乙乙'), 2/3)
        self.assertGreater(char_f1('孕妇禁用', '孕妇可用'), .5)  # wrong meaning may pass

    def test_evidence_preserves_symbol(self):
        c = {'drug': '甲', 'section': None, 'text': '3～10g。'}
        g = {'drug': '甲', 'evidence': '3~10g。'}
        self.assertFalse(gold_hit(c, g))
        c['text'] = '3 ~ 10g。'; self.assertTrue(gold_hit(c, g))

    def test_cross_partial_and_rank(self):
        q = {**self.q, 'gold': [self.gold, {'drug': '乙', 'section': '贮藏', 'evidence': '密闭。'}]}
        chunks = {'a': self.chunk, 'b': {'drug': '丙', 'section': '性状'}}
        s = retrieval_score(q, {'hits': [{'chunk_id': 'a', 'rank': 2}, {'chunk_id': 'b', 'rank': 1}]}, chunks)
        self.assertEqual(s['recall@1'], 0); self.assertEqual(s['recall@3'], .5); self.assertEqual(s['mrr'], .5)

    def test_citation_and_refusal(self):
        chunks = {'section-1': self.chunk}
        s = answer_score(self.q, self.row, chunks, .5)
        self.assertTrue(s['auto_correct']); self.assertEqual(s['char_f1'], 1)
        bad = answer_score(self.q, {**self.row, 'citations': ['section-1', 'missing']}, chunks, .5)
        self.assertFalse(bad['citation_correct'])
        refused = answer_score(self.q, {**self.row, 'refused': True}, chunks, .5)
        self.assertFalse(refused['auto_correct'])
        stats = aggregate_answers([s], [])
        self.assertIsNone(stats['citation_accuracy'])

    def test_missing_and_duplicates(self):
        with self.assertRaises(ValueError): validate_coverage([], {'q1': {}}, 'fixture')
        with self.assertRaises(ValueError): validate_coverage([{'qid': 'q1'}, {'qid': 'q1'}], {'q1': {}}, 'fixture')

    def test_sample_deterministic(self):
        pool = [{'qid': str(i), 'system': str(i%4), 'type': str(i%6)} for i in range(200)]
        self.assertEqual(select(pool, 50, 42), select(list(reversed(pool)), 50, 42))
        self.assertEqual(len(select(pool, 50, 42)), 50)
        with self.assertRaises(ValueError): select(pool, 201, 42)

    def test_agreement_missing_not_wrong(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write(d/'labels', [{'sample_id': 'H1', 'human_correct': None}, {'sample_id': 'H2', 'human_correct': True, 'reason': '同义正确', 'reviewer': 'A'}])
            write(d/'key', [{'sample_id': 'H1', 'system': 's', 'auto_correct': False, 'qid': 'a'}, {'sample_id': 'H2', 'system': 's', 'auto_correct': True, 'qid': 'b'}])
            r = agreement(d/'labels', d/'key', d/'result')
            self.assertEqual(r['completed_n'], 1); self.assertEqual(r['missing_n'], 1); self.assertEqual(r['agreement'], 1)

    def test_integration_outputs_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); (d/'outputs').mkdir()
            write(d/'q', [self.q]); save(d/'config', {'char_f1_threshold': .5, 'calibrated': False, 'llm_systems': ['rag']})
            for s in ('entry', 'section', 'fixed'):
                write(d/f'corpus_{s}.jsonl', [self.chunk] if s == 'section' else [])
            write(d/'outputs/answers_rag.jsonl', [self.row])
            write(d/'outputs/retrieval_demo_section.jsonl', [{'qid': 'q1', 'retriever': 'demo', 'corpus': 'section', 'hits': [{'chunk_id': 'section-1', 'rank': 1}]}])
            r = evaluate(d/'q', d, d/'outputs', d/'results', d/'config')
            self.assertEqual(len(r['metrics']), 4)
            summarize(d/'results')
            self.assertTrue((d/'results/answer_accuracy.svg').exists())
            sample(d/'results', d/'human', n=1)
            blind = read(d/'human/blind_review.jsonl')[0]
            self.assertNotIn('system', blind)
            self.assertNotIn('auto_correct', blind)
            self.assertIsNone(blind['human_correct'])
            with self.assertRaises(ValueError):
                sample(d/'results', d/'human', n=1)
            with self.assertRaises(ValueError):
                calibrate(d/'human/blind_review.jsonl', d/'human/PRIVATE_auto_key.jsonl',
                          d/'human/sample_manifest.json', d/'config', d/'frozen')


if __name__ == '__main__':
    unittest.main()
