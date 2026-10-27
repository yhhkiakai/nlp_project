"""Generate llm-norag, grounded RAG, and no-refusal RAG answers."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, load_jsonl, resolve_corpus_dir  # noqa: E402
from generation import ResponseCache, generate_answers, load_retrieval, save_answers  # noqa: E402
from llm import DEEPSEEK_API_BASE, DEEPSEEK_MODEL, THINKING_MODES, OpenAICompatibleClient  # noqa: E402

SYSTEMS = ("llm-norag", "rag", "rag-norefuse")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG answer generation")
    parser.add_argument("--queries", default=str(ROOT / "data/eval/dev.jsonl"))
    parser.add_argument("--corpus-dir", help="default: data/corpus or newest corpus_*/data/corpus")
    parser.add_argument("--retrieval-file", default=str(ROOT / "outputs/retrieval_bge-small-zh_section.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model")
    parser.add_argument("--api-base")
    parser.add_argument("--thinking", choices=THINKING_MODES,
                        help="DeepSeek thinking mode; default: disabled")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--cache", default=str(ROOT / "data/cache/llm_responses.jsonl"))
    parser.add_argument("--limit", type=int, help="only process the first N queries for smoke tests")
    args = parser.parse_args()

    if args.top_k < 1 or args.top_k > 10:
        parser.error("--top-k must be between 1 and 10")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    query_path = Path(args.queries)
    if not query_path.exists():
        parser.error(f"evaluation questions not found: {query_path}")
    try:
        corpus_dir = resolve_corpus_dir(args.corpus_dir)
        client = OpenAICompatibleClient(model=args.model, base_url=args.api_base,
                                        thinking=args.thinking)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    queries = load_jsonl(query_path)
    if args.limit is not None:
        queries = queries[:args.limit]
    chunk_rows = load_jsonl(corpus_dir / "corpus_section.jsonl")
    chunks = {chunk["chunk_id"]: chunk for chunk in chunk_rows}
    retrieval = None
    if any(system != "llm-norag" for system in args.systems):
        retrieval_path = Path(args.retrieval_file)
        if not retrieval_path.exists():
            parser.error(f"retrieval file not found: {retrieval_path}")
        retrieval = load_retrieval(retrieval_path)
    cache = ResponseCache(Path(args.cache))
    out_dir = Path(args.out_dir)
    print(f"Corpus: {corpus_dir}; model: {client.model}; API: {client.base_url}; "
          f"thinking: {client.thinking or 'provider-default'}; queries: {len(queries)}")
    for system in args.systems:
        rows = generate_answers(queries, chunks, retrieval, client, cache, system, args.top_k,
                                args.temperature, args.max_tokens)
        output = out_dir / f"answers_{system}.jsonl"
        save_answers(output, rows)
        print(f"Wrote {len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()
