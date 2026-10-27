"""Run BGE retrieval and write retrieval JSONL files.

Examples:
  python -I src/rag/run.py
  python -I src/rag/run.py --corpora section --k 5

LLM generation is intentionally not implemented yet.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, load_jsonl, resolve_corpus_dir, write_jsonl  # noqa: E402
from retrieval import BGEEncoder, MODEL_NAME, RETRIEVER_NAME, VectorRetriever  # noqa: E402

CORPORA = ("entry", "section", "fixed")


def main() -> None:
    parser = argparse.ArgumentParser(description="BGE retrieval runner")
    parser.add_argument("--queries", default=str(ROOT / "data/eval/dev.jsonl"))
    parser.add_argument("--corpus-dir", help="default: data/corpus or newest corpus_*/data/corpus")
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=list(CORPORA))
    parser.add_argument("--k", type=int, default=10, help="retrieval output depth (maximum 10 by default)")
    parser.add_argument("--embedding-model", default=MODEL_NAME)
    parser.add_argument("--device")
    parser.add_argument("--embedding-cache-dir", default=str(ROOT / "data/models/bge_cache"))
    args = parser.parse_args()

    if args.k < 1 or args.k > 10:
        parser.error("--k must be between 1 and 10 to match the shared output contract")
    query_path = Path(args.queries)
    if not query_path.exists():
        parser.error(f"evaluation questions not found: {query_path}")
    queries = load_jsonl(query_path)
    if any(not isinstance(row.get("qid"), str) or not isinstance(row.get("question"), str) for row in queries):
        parser.error("each query must contain string fields qid and question")
    if len({row["qid"] for row in queries}) != len(queries):
        parser.error("query qid values must be unique")
    try:
        corpus_dir = resolve_corpus_dir(args.corpus_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    out_dir = Path(args.out_dir)
    embedding_cache_dir = Path(args.embedding_cache_dir)
    encoder = BGEEncoder(args.embedding_model, device=args.device,
                         cache_folder=ROOT / "data/models/huggingface")
    print(f"Corpus: {corpus_dir}")
    print(f"BGE model: {args.embedding_model}; queries: {len(queries)}; retrieval depth: {args.k}")

    for corpus_name in args.corpora:
        chunks = load_jsonl(corpus_dir / f"corpus_{corpus_name}.jsonl")
        retriever = VectorRetriever(chunks, encoder, embedding_cache_dir / f"{corpus_name}.npz")
        found = retriever.search_many([row["question"] for row in queries], args.k)
        rows = []
        for query, hits in zip(queries, found):
            hit_rows = [{"chunk_id": chunk["chunk_id"], "score": round(score, 6), "rank": rank}
                        for rank, (chunk, score) in enumerate(hits, 1)]
            rows.append({"qid": query["qid"], "retriever": RETRIEVER_NAME,
                         "corpus": corpus_name, "hits": hit_rows})
        write_jsonl(out_dir / f"retrieval_{RETRIEVER_NAME}_{corpus_name}.jsonl", rows)
        print(f"{corpus_name}: {len(chunks)} chunks indexed -> retrieval_{RETRIEVER_NAME}_{corpus_name}.jsonl")


if __name__ == "__main__":
    main()
