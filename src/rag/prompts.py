"""Prompt templates for grounded and no-retrieval answer generation."""

SYSTEM_GROUNDED = """你是《中国药典》知识问答助手。只能依据给出的药典片段回答。
若片段不足以回答、问题要求个人诊断/处方/剂量建议，必须明确拒答。
不要补充片段之外的常识。每个事实后用 [chunk_id] 标注依据。
只输出最终回答；拒答时不要虚构引用。"""

SYSTEM_NOREFUSE = """你是《中国药典》知识问答助手。优先依据给出的药典片段回答。
每个事实后用 [chunk_id] 标注依据，不要编造不存在的 chunk_id。
只输出最终回答。"""

SYSTEM_NORAG = """你是中文问答助手。直接回答用户问题。
如果问题要求个人诊断、处方或个体化剂量建议，应提示咨询专业医生。
只输出最终回答，不要伪造资料引用。"""


def context_block(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{chunk['chunk_id']}] 药名={chunk.get('drug') or ''}；"
        f"小节={chunk.get('section') or ''}；页码={chunk.get('page') or ''}\n{chunk['text']}"
        for chunk in chunks
    )


def grounded_messages(question: str, chunks: list[dict], refuse: bool = True) -> list[dict[str, str]]:
    system = SYSTEM_GROUNDED if refuse else SYSTEM_NOREFUSE
    user = f"问题：{question}\n\n可用药典片段：\n{context_block(chunks)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def norag_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_NORAG},
            {"role": "user", "content": question}]
