"""网页演示：输入一个问题，并排对比规则问答、BM25、bge 向量检索和大模型的结果。

可选功能，不在复现主流程里，不改 outputs/ 和任何现有脚本的行为。只依赖项目 requirements.txt 和 Python 标准库。

用法：.venv/Scripts/python -I -X utf8 src/demo/app.py [--port 8000] [--corpus-dir data/corpus] [--device cpu]
然后用浏览器打开 http://127.0.0.1:8000 ，Ctrl+C 退出。

系统（都只用按小节切块的语料）：
  rule       规则问答，src/baseline/rule_qa.py
  bm25       BM25 + jieba 药名词典分词，即批量实验里的 bm25-jieba-dict / section
  bge        bge-small-zh 向量检索，src/rag/retrieval.py，向量缓存和 src/rag/run.py 共用
  rag        bge 取前 k 块 + DeepSeek 生成，src/rag/generation.py
  llm-norag  DeepSeek 无检索直接回答
大模型两项需要环境变量 DEEPSEEK_API_KEY，启动时没有就只禁用这两项。提示、参数和回答缓存
（data/cache/llm_responses.jsonl）都和 src/rag/generate.py 相同，同一个问题再问一次直接读缓存，不重复计费。
"""
import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
# -I 模式下脚本目录不在 sys.path 中。两个目录都有 run.py，这里不 import run
sys.path[:0] = [str(ROOT / "src/baseline"), str(ROOT / "src/rag")]

from common import load_jsonl, resolve_corpus_dir  # noqa: E402  （src/rag/common.py）
from generation import ResponseCache, generate_answers  # noqa: E402
from llm import OpenAICompatibleClient  # noqa: E402
from retrieval import MODEL_NAME, BGEEncoder, VectorRetriever  # noqa: E402
from rule_qa import RuleQA  # noqa: E402

SYSTEMS = {
    "rule": "规则问答（非大模型）",
    "bm25": "BM25 检索（jieba + 药名词典）",
    "bge": "bge-small-zh 向量检索",
    "rag": "RAG：bge 检索 + DeepSeek 生成",
    "llm-norag": "大模型无检索（DeepSeek）",
}
# 每个系统依赖哪些组件；BM25 直接用规则问答里建好的索引
NEEDS = {"rule": ("rule",), "bm25": ("rule",), "bge": ("bge",), "rag": ("bge", "llm"), "llm-norag": ("llm",)}
MAX_QUESTION = 200
MAX_BODY = 4096


def parse_request(body) -> tuple[str, list[str], int]:
    """校验 /api/ask 的请求体，返回 (问题, 系统列表, top_k)。不合法时抛 ValueError，信息直接给用户看。"""
    if not isinstance(body, dict):
        raise ValueError("请求体必须是 JSON 对象")
    q = body.get("question")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("问题不能为空")
    q = q.strip()
    if len(q) > MAX_QUESTION:
        raise ValueError(f"问题不能超过 {MAX_QUESTION} 字")
    systems = body.get("systems")
    if not isinstance(systems, list) or not systems or any(s not in SYSTEMS for s in systems):
        raise ValueError(f"systems 必须是非空列表，可选 {'、'.join(SYSTEMS)}")
    k = body.get("top_k", 5)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 10:
        raise ValueError("top_k 必须是 1～10 的整数")
    return q, list(dict.fromkeys(systems)), k


class Demo:
    """持有各系统的组件。组件为 None 表示不可用，原因记在 reasons 里。"""

    def __init__(self, chunks: list[dict], rule=None, bge=None, client=None, cache=None,
                 reasons: dict[str, str] | None = None):
        self.chunks = {c["chunk_id"]: c for c in chunks}
        self.order = [c["chunk_id"] for c in chunks]  # BM25 返回的是块的下标
        self.parts = {"rule": rule, "bge": bge, "llm": client}
        self.rule, self.bge, self.client, self.cache = rule, bge, client, cache
        self.reasons = dict(reasons or {})
        self.lock = threading.Lock()  # 组件不保证线程安全，请求串行处理

    def missing(self, system: str) -> str | None:
        """系统不可用的原因；可用时返回 None。"""
        for name in NEEDS[system]:
            if self.parts[name] is None:
                return self.reasons.get(name, "未加载")
        return None

    def status(self) -> dict:
        return {"systems": [{"id": s, "label": label, "available": self.missing(s) is None,
                             "reason": self.missing(s)} for s, label in SYSTEMS.items()],
                "model": getattr(self.client, "model", None), "max_question": MAX_QUESTION,
                "chunks": len(self.chunks)}

    def ask(self, body) -> dict:
        q, systems, k = parse_request(body)
        results = {}
        with self.lock:
            for s in systems:
                reason = self.missing(s)
                if reason:
                    results[s] = {"ok": False, "error": f"不可用：{reason}"}
                    continue
                start = time.perf_counter()
                try:
                    results[s] = {"ok": True, **self.run(s, q, k)}
                except Exception as exc:  # 一个系统出错不影响其他系统
                    results[s] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                results[s]["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return {"question": q, "top_k": k, "results": results}

    def run(self, system: str, q: str, k: int) -> dict:
        if system == "rule":
            r = self.rule.answer(q)
            return {"kind": "answer", "answer": r["answer"], "refused": r["refused"], "reason": r["reason"],
                    "citations": [self.info(c) for c in r["citations"]]}
        if system == "bm25":
            terms = self.rule.tokenize(q)
            hits = self.rule.bm25.search(terms, k)
            return {"kind": "retrieval", "terms": terms,
                    "hits": [self.info(self.order[i], rank=n, score=round(s, 4)) for n, (i, s) in enumerate(hits, 1)]}
        if system == "bge":
            hits = self.bge.search_many([q], k)[0]
            return {"kind": "retrieval",
                    "hits": [self.info(c["chunk_id"], rank=n, score=round(s, 4)) for n, (c, s) in enumerate(hits, 1)]}
        # rag / llm-norag：直接调 generate_answers，和批量实验共用提示、参数和缓存；它不写 outputs/
        retrieval, hits = None, []
        if system == "rag":
            hits = self.bge.search_many([q], k)[0]
            retrieval = {"demo": {"hits": [{"chunk_id": c["chunk_id"]} for c, _ in hits]}}
        row = generate_answers([{"qid": "demo", "question": q}], self.chunks, retrieval, self.client, self.cache,
                               system, top_k=k)[0]
        out = {"kind": "answer", "answer": row["answer"], "refused": row["refused"],
               "citations": [self.info(c) for c in row["citations"] if c in self.chunks],
               "latency_ms": row["latency_ms"], "tokens": row["tokens"], "cached": row["cached"]}
        if retrieval:
            out["context"] = [self.info(c["chunk_id"], rank=n, score=round(s, 4)) for n, (c, s) in enumerate(hits, 1)]
            out["citation_check"] = row["citation_check"]
        return out

    def info(self, chunk_id: str, **extra) -> dict:
        c = self.chunks[chunk_id]
        return {"chunk_id": chunk_id, "drug": c["drug"], "variant": c["variant"], "part": c["part"],
                "section": c["section"], "page": c["page"], "text": c["text"], **extra}


def load(corpus_dir: Path, min_score: float = 8.0, device: str | None = None) -> Demo:
    """加载全部组件。某个组件加载失败只禁用依赖它的系统。"""
    chunks = load_jsonl(corpus_dir / "corpus_section.jsonl")
    rule = bge = client = None
    reasons = {}
    t = time.perf_counter()
    print(f"语料：{corpus_dir}（{len(chunks)} 块）\n加载规则问答和 BM25……", flush=True)
    try:
        rule = RuleQA(chunks, str(corpus_dir / "drugs.tsv"), min_score, str(corpus_dir / "drug_dict.txt"))
    except Exception as exc:
        reasons["rule"] = f"规则问答加载失败：{exc}"
    print(f"  {time.perf_counter() - t:.1f}s\n加载 bge-small-zh（没有向量缓存时要现场编码约 1 分钟）……", flush=True)
    t = time.perf_counter()
    try:
        encoder = BGEEncoder(MODEL_NAME, device=device, cache_folder=ROOT / "data/models/huggingface")
        bge = VectorRetriever(chunks, encoder, ROOT / "data/models/bge_cache/section.npz")
    except Exception as exc:
        reasons["bge"] = f"bge 加载失败：{exc}"
    print(f"  {time.perf_counter() - t:.1f}s", flush=True)
    try:
        client = OpenAICompatibleClient()
    except ValueError:
        reasons["llm"] = "未设置环境变量 DEEPSEEK_API_KEY"
    for reason in reasons.values():
        print(f"  注意：{reason}", flush=True)
    return Demo(chunks, rule, bge, client, ResponseCache(ROOT / "data/cache/llm_responses.jsonl"), reasons)


def make_handler(demo: Demo, page: Path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self.check_host():
                return
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self.send(HTTPStatus.OK, page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self.send_json(HTTPStatus.OK, demo.status())
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "没有这个地址"})

        def do_POST(self):
            if not self.check_host():
                return
            if urlsplit(self.path).path != "/api/ask":
                return self.send_json(HTTPStatus.NOT_FOUND, {"error": "没有这个地址"})
            # 要求 JSON：别的网站跨域发来的简单请求带不了这个类型，避免被人借本机的 API Key 调用
            if self.headers.get_content_type() != "application/json":
                return self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type 必须是 application/json"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError("请求体为空或过大")
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise ValueError("请求体不是合法的 JSON") from None
                result = demo.ask(body)
            except ValueError as exc:
                return self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            self.send_json(HTTPStatus.OK, result)

        def check_host(self) -> bool:
            """只接受用 127.0.0.1 或 localhost 访问，防止 DNS 重绑定。"""
            port = self.server.server_address[1]
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "只能通过 127.0.0.1 或 localhost 访问"})
            return False

        def send_json(self, code: int, obj) -> None:
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def send(self, code: int, data: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="药典问答网页演示")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--corpus-dir", help="默认 data/corpus，查找顺序同 src/rag/run.py")
    ap.add_argument("--min-score", type=float, default=8.0, help="规则问答兜底检索的拒答阈值，同 src/baseline/run.py")
    ap.add_argument("--device", help="bge 用的设备，cpu 或 cuda；默认自动选择")
    args = ap.parse_args()
    try:
        corpus_dir = resolve_corpus_dir(args.corpus_dir)
    except FileNotFoundError as exc:
        ap.error(str(exc))
    demo = load(corpus_dir, args.min_score, args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo, Path(__file__).with_name("index.html")))
    print(f"已启动：http://127.0.0.1:{args.port}  （Ctrl+C 退出）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
