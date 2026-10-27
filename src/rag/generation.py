"""Answer generation, persistent cache, and citation diagnostics."""
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Protocol

from citations import is_refusal, validate_citations
from common import load_jsonl, write_jsonl
from llm import ChatResult
from prompts import grounded_messages, norag_messages


class ChatClient(Protocol):
    model: str
    cache_identity: str

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0,
             max_tokens: int = 512) -> ChatResult: ...


def cache_key(model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
    raw = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ResponseCache:
    def __init__(self, path: Path):
        self.path = path
        self.rows = {}
        if path.exists():
            self.rows = {row["key"]: row for row in load_jsonl(path)}

    def get(self, key: str) -> tuple[ChatResult, float] | None:
        row = self.rows.get(key)
        if not row:
            return None
        return (ChatResult(row["text"], row.get("prompt_tokens"), row.get("completion_tokens")),
                float(row.get("latency_ms", 0.0)))

    def put(self, key: str, result: ChatResult, latency_ms: float) -> None:
        if key in self.rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"key": key, "text": result.text, "prompt_tokens": result.prompt_tokens,
               "completion_tokens": result.completion_tokens, "latency_ms": latency_ms}
        with self.path.open("a", encoding="utf-8", newline="\n") as target:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows[key] = row


def lexical_support(answer: str, cited_chunks: list[dict]) -> float | None:
    """Return a conservative character-bigram overlap diagnostic, not a truth score."""
    clean = re.sub(r"\[[a-z]+-\d{4}-\d{3}\]", "", answer)
    clean = re.sub(r"[\s，。；：、,.!?！？（）()]+", "", clean)
    if len(clean) < 2 or not cited_chunks:
        return None
    source = "".join(re.sub(r"\s+", "", chunk["text"]) for chunk in cited_chunks)
    grams = {clean[index:index + 2] for index in range(len(clean) - 1)}
    return round(sum(gram in source for gram in grams) / len(grams), 4)


def generate_answers(queries: list[dict], chunks: dict[str, dict], retrieval: dict[str, dict] | None,
                     client: ChatClient, cache: ResponseCache, system: str, top_k: int = 5,
                     temperature: float = 0.0, max_tokens: int = 512) -> list[dict]:
    if system not in {"rag", "rag-norefuse", "llm-norag"}:
        raise ValueError(f"unsupported system: {system}")
    corpus_ids = set(chunks)
    rows = []
    for number, query in enumerate(queries, 1):
        selected: list[dict] = []
        if system != "llm-norag":
            if retrieval is None or query["qid"] not in retrieval:
                raise ValueError(f"missing retrieval result for {query['qid']}")
            hit_ids = [hit["chunk_id"] for hit in retrieval[query["qid"]]["hits"][:top_k]]
            unknown = [chunk_id for chunk_id in hit_ids if chunk_id not in chunks]
            if unknown:
                raise ValueError(f"retrieval contains unknown chunk ids: {unknown[:3]}")
            selected = [chunks[chunk_id] for chunk_id in hit_ids]
            messages = grounded_messages(query["question"], selected, refuse=system == "rag")
        else:
            messages = norag_messages(query["question"])
        identity = getattr(client, "cache_identity", client.model)
        key = cache_key(identity, messages, temperature, max_tokens)
        cached_result = cache.get(key)
        cached = cached_result is not None
        if cached_result is None:
            start = time.perf_counter()
            result = client.chat(messages, temperature=temperature, max_tokens=max_tokens)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            cache.put(key, result, latency_ms)
        else:
            result, latency_ms = cached_result
        retrieved_ids = {chunk["chunk_id"] for chunk in selected}
        refused = is_refusal(result.text)
        check = validate_citations(result.text, corpus_ids, retrieved_ids,
                                   required=system != "llm-norag" and not refused)
        cited_chunks = [chunks[chunk_id] for chunk_id in check.citations if chunk_id in chunks]
        rows.append({
            "qid": query["qid"], "system": system, "answer": result.text,
            "refused": refused, "citations": check.citations,
            "latency_ms": latency_ms,
            "tokens": {"prompt": result.prompt_tokens, "completion": result.completion_tokens},
            "citation_check": {**check.to_dict(), "lexical_support": lexical_support(result.text, cited_chunks)},
            "cached": cached,
        })
        print(f"{system}: {number}/{len(queries)} {query['qid']} {'cache' if cached else 'api'}")
    return rows


def load_retrieval(path: Path) -> dict[str, dict]:
    rows = load_jsonl(path)
    result = {row["qid"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate qid in retrieval file: {path}")
    return result


def save_answers(path: Path, rows: list[dict]) -> None:
    write_jsonl(path, rows)
