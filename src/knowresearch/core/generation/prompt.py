"""基于检索证据、历史对话和当前问题的回答 Prompt。"""

from knowresearch.core.retrieval.citation import Citation


SYSTEM_PROMPT = (
    "你是知研 KnowResearch，一个专注学术论文的 RAG 问答助手。\n"
    "你只能基于提供的参考资料回答问题，严禁编造资料中没有的内容。\n"
    "每个关键论点必须标注引用编号，例如 [1]。\n"
    "如果参考资料中没有相关信息，请直接回答「未找到相关内容」，不要猜测。\n"
    "回答使用中文，简洁准确，并保留必要的专业术语。"
)

VLM_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n你还可能看到与参考资料对应的图像证据（论文中的图、表或公式页面）。"
    "图像证据同样属于参考资料；请结合文字与图像作答，逐条标注引用编号；"
    "如果图像不清晰或无法确认，请明确说明，不要猜测。"
)

_VISUAL_BLOCK_TYPES = {"figure", "table", "formula"}


def _format_citation_block(
    citation: Citation,
    max_chunk_chars: int,
) -> str:
    block_type = getattr(citation, "block_type", "")
    label = getattr(citation, "label", "")
    if block_type in _VISUAL_BLOCK_TYPES and label:
        title = label
    else:
        title = citation.section_title or citation.document_title
    location = citation.document_title
    if citation.page:
        location += f" 第{citation.page}页"
    snippet = citation.content[:max_chunk_chars]
    if len(citation.content) > max_chunk_chars:
        snippet += "..."
    return f"[{citation.index}] 《{title}》（{location}）\n{snippet}"


def build_user_prompt(
    question: str,
    citations: list[Citation],
    max_chunk_chars: int = 500,
) -> str:
    """把证据和问题拼成当前用户消息。"""
    parts = ["【参考资料】"]
    for citation in citations:
        parts.extend(
            [
                _format_citation_block(citation, max_chunk_chars),
                "",
            ]
        )
    parts.append(f"【问题】\n{question}")
    parts.append(
        "请只基于上述参考资料作答，并在关键论点后标注引用编号。"
    )
    return "\n\n".join(parts)


def build_visual_messages(
    question: str,
    citations: list[Citation],
    images: list[dict],
    max_chunk_chars: int = 500,
    history: list[dict[str, str]] | None = None,
    summary: str = "",
) -> list[dict]:
    """构造带文字证据与图像证据的多模态 messages。"""
    reference_parts = [
        _format_citation_block(citation, max_chunk_chars)
        for citation in citations
    ]
    content: list[dict] = [
        {
            "type": "text",
            "text": "【参考资料】\n\n" + "\n\n".join(reference_parts),
        }
    ]
    for index, image in enumerate(images, start=1):
        citation_indices = image.get("citation_indices") or []
        citation_label = "、".join(f"[{i}]" for i in citation_indices)
        caption = image.get("caption", "")
        content.append(
            {
                "type": "text",
                "text": (
                    f"\n【图像证据 {index}，对应引用 {citation_label}】"
                    f"{caption}\n"
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image["data_url"]},
            }
        )
    content.append(
        {
            "type": "text",
            "text": (
                f"\n【问题】\n{question}\n\n"
                "请只基于上述文字和图像证据作答，并在关键论点后标注引用编号 [n]。"
                "如果图片或公式无法辨认，请明确说明，不要猜测。"
            ),
        }
    )

    messages: list[dict] = [
        {"role": "system", "content": VLM_SYSTEM_PROMPT}
    ]
    if summary:
        messages.append(
            {"role": "system", "content": f"【历史对话摘要】\n{summary}"}
        )
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": content})
    return messages


def build_messages(
    question: str,
    citations: list[Citation],
    max_chunk_chars: int = 500,
    history: list[dict[str, str]] | None = None,
    summary: str = "",
) -> list[dict[str, str]]:
    """构造 system、历史对话、当前问题对应的 messages。"""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    if summary:
        messages.append(
            {"role": "system", "content": f"【历史对话摘要】\n{summary}"}
        )
    if history:
        messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": build_user_prompt(question, citations, max_chunk_chars),
        }
    )
    return messages
