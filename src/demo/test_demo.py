"""网页演示的离线测试：用假组件，不加载模型、不联网。

用法：.venv/Scripts/python -X utf8 -m unittest discover -s src/demo -p test_demo.py -v
"""
import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import app
from llm import ChatResult

CHUNKS = [
    {"chunk_id": "section-0000-000", "drug": "防风", "variant": None, "part": "药材", "section": "来源",
     "page": 10, "text": "防风【来源】本品为伞形科植物防风的干燥根。"},
    {"chunk_id": "section-0000-001", "drug": "防风", "variant": None, "part": "药材", "section": "贮藏",
     "page": 10, "text": "防风【贮藏】置阴凉干燥处，防蛀。"},
]


class FakeBM25:
    def search(self, terms, k):
        return [(1, 3.5), (0, 1.25)][:k]


class FakeRule:
    bm25 = FakeBM25()

    def tokenize(self, q):
        return ["防风", "贮藏"]

    def answer(self, q):
        return {"answer": "置阴凉干燥处，防蛀。", "refused": False, "citations": ["section-0000-001"],
                "reason": "药名 防风；小节 贮藏"}


class FakeBGE:
    def search_many(self, questions, k):
        return [[(CHUNKS[0], 0.9), (CHUNKS[1], 0.8)][:k] for _ in questions]


class BrokenBGE:
    def search_many(self, questions, k):
        raise RuntimeError("向量检索坏了")


class FakeClient:
    model = "fake"
    cache_identity = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=512):
        self.calls += 1
        return ChatResult("本品为伞形科植物防风的干燥根。[section-0000-000]", 100, 20)


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = app.ResponseCache(Path(self.tmp.name) / "cache.jsonl")
        self.client = FakeClient()

    def tearDown(self):
        self.tmp.cleanup()

    def demo(self, **kw):
        parts = {"rule": FakeRule(), "bge": FakeBGE(), "client": self.client, "cache": self.cache, **kw}
        return app.Demo(CHUNKS, **parts)

    def test_parse_request(self):
        self.assertEqual(app.parse_request({"question": " 防风 ", "systems": ["rule", "rule"]}), ("防风", ["rule"], 5))
        bad = [None, [], {"systems": ["rule"]}, {"question": "  ", "systems": ["rule"]},
               {"question": "x" * (app.MAX_QUESTION + 1), "systems": ["rule"]},
               {"question": "防风", "systems": []}, {"question": "防风", "systems": ["rm -rf"]},
               {"question": "防风", "systems": "rule"}, {"question": "防风", "systems": ["rule"], "top_k": 0},
               {"question": "防风", "systems": ["rule"], "top_k": 11}, {"question": "防风", "systems": ["rule"], "top_k": True},
               {"question": "防风", "systems": ["rule"], "top_k": "5"}]
        for body in bad:
            with self.subTest(body=body), self.assertRaises(ValueError):
                app.parse_request(body)

    def test_all_systems(self):
        r = self.demo().ask({"question": "防风怎么保存", "systems": list(app.SYSTEMS), "top_k": 2})["results"]
        self.assertTrue(all(x["ok"] for x in r.values()), r)
        self.assertEqual([c["chunk_id"] for c in r["rule"]["citations"]], ["section-0000-001"])
        self.assertEqual([h["chunk_id"] for h in r["bm25"]["hits"]], ["section-0000-001", "section-0000-000"])
        self.assertEqual(r["bm25"]["hits"][0]["rank"], 1)
        self.assertEqual(r["bge"]["hits"][0]["page"], 10)
        self.assertEqual([c["chunk_id"] for c in r["rag"]["context"]], ["section-0000-000", "section-0000-001"])
        self.assertEqual(r["rag"]["context"][0]["score"], 0.9)
        self.assertTrue(r["rag"]["citation_check"]["valid"])
        self.assertNotIn("context", r["llm-norag"])

    def test_cache_reused(self):
        demo = self.demo()
        body = {"question": "防风的来源是什么", "systems": ["rag"]}
        first = demo.ask(body)["results"]["rag"]
        second = demo.ask(body)["results"]["rag"]
        self.assertEqual((first["cached"], second["cached"], self.client.calls), (False, True, 1))

    def test_one_failure_isolated(self):
        r = self.demo(bge=BrokenBGE()).ask({"question": "防风", "systems": ["rule", "bge", "rag"]})["results"]
        self.assertTrue(r["rule"]["ok"])
        self.assertFalse(r["bge"]["ok"])
        self.assertIn("向量检索坏了", r["bge"]["error"])
        self.assertFalse(r["rag"]["ok"])

    def test_without_key(self):
        demo = self.demo(client=None, reasons={"llm": "未设置环境变量 DEEPSEEK_API_KEY"})
        available = {s["id"]: s["available"] for s in demo.status()["systems"]}
        self.assertEqual(available, {"rule": True, "bm25": True, "bge": True, "rag": False, "llm-norag": False})
        r = demo.ask({"question": "防风", "systems": ["rule", "rag"]})["results"]
        self.assertTrue(r["rule"]["ok"])
        self.assertIn("DEEPSEEK_API_KEY", r["rag"]["error"])


class HandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        page = Path(cls.tmp.name) / "index.html"
        page.write_text("<p>ok</p>", encoding="utf-8")
        demo = app.Demo(CHUNKS, FakeRule(), FakeBGE(), None, None, {"llm": "未设置环境变量 DEEPSEEK_API_KEY"})
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(demo, page))
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data

    def test_page_and_status(self):
        self.assertEqual(self.request("GET", "/"), (200, b"<p>ok</p>"))
        code, data = self.request("GET", "/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(len(json.loads(data)["systems"]), len(app.SYSTEMS))
        self.assertEqual(self.request("GET", "/../app.py")[0], 404)

    def test_ask(self):
        body = json.dumps({"question": "防风怎么保存", "systems": ["rule"]}, ensure_ascii=False).encode("utf-8")
        code, data = self.request("POST", "/api/ask", body, {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["results"]["rule"]["answer"], "置阴凉干燥处，防蛀。")

    def test_rejects(self):
        ok = json.dumps({"question": "防风", "systems": ["rule"]}).encode("utf-8")
        cases = [
            (ok, {"Content-Type": "text/plain"}, 415),
            (b"{not json", {"Content-Type": "application/json"}, 400),
            (json.dumps({"question": "", "systems": ["rule"]}).encode(), {"Content-Type": "application/json"}, 400),
            (b"x" * (app.MAX_BODY + 1), {"Content-Type": "application/json"}, 400),
            (ok, {"Content-Type": "application/json", "Host": "evil.example:80"}, 403),
        ]
        for body, headers, expected in cases:
            with self.subTest(expected=expected, headers=headers):
                self.assertEqual(self.request("POST", "/api/ask", body, headers)[0], expected)


if __name__ == "__main__":
    unittest.main()
