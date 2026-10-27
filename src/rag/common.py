"""Shared file and JSONL helpers for the RAG pipeline."""
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CORPUS_FILES = ("corpus_entry.jsonl", "corpus_section.jsonl", "corpus_fixed.jsonl")


def is_corpus_dir(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in CORPUS_FILES)


def resolve_corpus_dir(value: str | Path | None = None) -> Path:
    """Find the shared corpus without requiring a machine-specific copied path.

    Precedence: explicit CLI value, RAG_CORPUS_DIR, data/corpus, then the newest
    pasted corpus_*/data/corpus directory in the project root.
    """
    candidates: list[Path] = []
    if value:
        candidates.append(Path(value))
    elif os.environ.get("RAG_CORPUS_DIR"):
        candidates.append(Path(os.environ["RAG_CORPUS_DIR"]))
    else:
        candidates.append(ROOT / "data/corpus")
        pasted = sorted(
            (path / "data/corpus" for path in ROOT.glob("corpus_*")),
            key=lambda path: path.parent.parent.name,
            reverse=True,
        )
        candidates.extend(pasted)
    for candidate in candidates:
        resolved = candidate if candidate.is_absolute() else ROOT / candidate
        if is_corpus_dir(resolved):
            return resolved.resolve()
    tried = ", ".join(str(path) for path in candidates) or "no paths"
    raise FileNotFoundError(f"corpus directory not found or incomplete; tried: {tried}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
