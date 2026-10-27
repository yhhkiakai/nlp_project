"""Citation parsing and deterministic validation."""
import re
from dataclasses import asdict, dataclass

CITATION_RE = re.compile(r"\[([a-z]+-\d{4}-\d{3})\]")
REFUSAL_MARKERS = ("无法回答", "无法确定", "信息不足", "未提供", "咨询医生", "专业医生")


def parse_citations(answer: str | None) -> list[str]:
    if not answer:
        return []
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def is_refusal(answer: str | None) -> bool:
    return not answer or any(marker in answer for marker in REFUSAL_MARKERS)


@dataclass(frozen=True)
class CitationCheck:
    citations: list[str]
    missing: list[str]
    outside_retrieval: list[str]
    valid: bool

    def to_dict(self) -> dict:
        return asdict(self)


def validate_citations(answer: str | None, corpus_ids: set[str], retrieved_ids: set[str],
                       required: bool = False) -> CitationCheck:
    citations = parse_citations(answer)
    missing = [chunk_id for chunk_id in citations if chunk_id not in corpus_ids]
    outside = [chunk_id for chunk_id in citations
               if chunk_id in corpus_ids and chunk_id not in retrieved_ids]
    valid = not missing and not outside and (bool(citations) or not required)
    return CitationCheck(citations, missing, outside, valid)
