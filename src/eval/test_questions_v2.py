"""Independent contract checks for the current 200-question v2 files."""
import collections
import json
import unittest
from pathlib import Path
from repair_dataset import normalized, fact_keys

ROOT = Path(__file__).resolve().parents[2]


def read(name):
    return [json.loads(line) for line in (ROOT/'data/eval'/name).read_text(encoding='utf-8').splitlines() if line.strip()]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.all = read('all_200_v2.jsonl')
        self.dev = read('dev.jsonl')
        self.test = read('test.jsonl')

    def test_counts(self):
        self.assertEqual(len(self.dev), 50)
        self.assertEqual(len(self.test), 150)
        self.assertEqual(collections.Counter(r['type'] for r in self.all),
                         {'exact':60,'alias':30,'colloquial':50,'cross':20,'unanswerable':20,'out_of_scope':20})
        self.assertEqual({r['qid'] for r in self.all}, {r['qid'] for r in self.dev+self.test})

    def test_no_duplicates(self):
        self.assertEqual(len({r['qid'] for r in self.all}), 200)
        self.assertEqual(len({normalized(r['question']) for r in self.all}), 200)

    def test_no_leakage(self):
        for key in ['qid','group_id']:
            self.assertFalse({r[key] for r in self.dev} & {r[key] for r in self.test})
        a=set().union(*(fact_keys(r) for r in self.dev))
        b=set().union(*(fact_keys(r) for r in self.test))
        self.assertFalse(a & b)

    def test_gold_contract(self):
        for row in self.all:
            if row['type'] in {'unanswerable','out_of_scope'}:
                self.assertEqual(row['gold'], [])
                self.assertIsNone(row['answer'])
            else:
                self.assertTrue(row['gold'])
                self.assertTrue(row['answer'])
                for g in row['gold']:
                    self.assertNotIn('chunk_id', g)
                    self.assertTrue(g['evidence'])
                    self.assertNotIn('【', g['evidence'])
            if row['type']=='cross': self.assertEqual(len(row['gold']), 2)

    def test_review_and_dictionary(self):
        for row in self.all:
            self.assertIn('待方面一',row['review_status'])
            if row['type']=='alias':
                self.assertEqual(row['alias_source']['kind'],'pinyin')
                self.assertIn(row['alias_source']['value'],row['question'])
                self.assertEqual(row['alias_source']['canonical'],row['gold'][0]['drug'])

    def test_drug_distribution(self):
        counts=collections.Counter(g['drug'] for r in self.all for g in r['gold'])
        self.assertLessEqual(max(counts.values()),3)
        self.assertNotIn('山豆根',counts)


if __name__=='__main__': unittest.main()
