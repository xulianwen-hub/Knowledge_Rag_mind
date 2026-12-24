"""从 PDF 中抽取图/表/公式的视觉块，并生成懒处理用的锚点 chunk。

当前实现基于 PyMuPDF 的文本块与字体信息做启发式抽取：
- 图/表：识别 "图 N"/"表 N" 标题块，生成 anchor chunk，保存整页裁图；
- 公式：识别数学字体/数学符号行，生成页面级公式 anchor；
- 不调用任何 VLM，不做语义描述。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import pymupdf as fitz

from knowresearch.core.schemas import Chunk, Document, SectionBlock


_CAPTION_RE = re.compile(
    r"^\s*(?P<kind>图|表|Figure|Fig\.?|Table|Tab\.?)\s*"
    r"(?P<number>[0-9０-９]+(?:\s*[-–—－.．]\s*[0-9０-９]+)*)",
    re.IGNORECASE,
)
_FIGURE_REF_RE = re.compile(
    r"(?:图|Figure|Fig\.?)\s*([0-9０-９]+(?:\s*[-–—－.．]\s*[0-9０-９]+)*)",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(
    r"(?:表|Table|Tab\.?)\s*([0-9０-９]+(?:\s*[-–—－.．]\s*[0-9０-９]+)*)",
    re.IGNORECASE,
)
_FORMULA_REF_RE = re.compile(
    r"(?:式|公式|Equation|Eq\.?)\s*[（(]?\s*([0-9]+(?:[.\-–—][0-9]+)*)\s*[)）]?",
    re.IGNORECASE,
)
_EQ_NUMBER_RE = re.compile(r"[（(]\s*([0-9]+(?:[.\-–—][0-9]+)*)\s*[)）]\s*$")
_CHAPTER_EQ_NUMBER_RE = re.compile(r"[（(]\s*([0-9]+(?:[.\-–—][0-9]+)+)\s*[)）]")
_MATH_SYMBOL_RE = re.compile(r"[=+−×÷∑∫√∂∇≤≥≈∈∉∞αβγδεζηθικλμνξπρστυφχψω]")
_MATH_FONT_HINT = re.compile(r"math|symbol|cmmi|cmsy|cmex|stix|mtextra", re.I)
_BAD_CAPTION_RE = re.compile(
    r"[。；]|所示|可知|表明|显示|分别|如图|见图|见表|从图|中灰色|从上向下|"
    r"如下|其中|这种|该图|该表|本文"
)
_BAD_CAPTION_TAIL = re.compile(r"[，、,;；：:]\s*$")
_FRONT_MATTER_RE = re.compile(r"收稿日期|基金项目|作者简介|文章编号")


@dataclass
class _CaptionCandidate:
    kind: str
    number: str
    label: str
    canonical: str
    text: str
    bbox: tuple[float, float, float, float]
    lang: str
    lines: int


@dataclass
class _TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    is_caption: bool = False


@dataclass
class VisualExtraction:
    chunks: list[Chunk] = field(default_factory=list)
    page_images: dict[str, bytes] = field(default_factory=dict)


def _estimate_tokens(text: str) -> int:
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    english = len(re.findall(r"[a-zA-Z]+", text))
    return chinese + english


def _normalize_number(number: str) -> str:
    value = unicodedata.normalize("NFKC", number)
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[–—－.．]", "-", value)
    return value.strip("-")


def _caption_kind(raw_kind: str) -> str:
    lowered = raw_kind.lower()
    if "图" in raw_kind or lowered.startswith("fig"):
        return "figure"
    return "table"


def _caption_label(kind: str, number: str, raw_kind: str) -> str:
    if kind == "figure":
        return f"图 {number}" if "图" in raw_kind or not raw_kind.isascii() else f"Fig. {number}"
    return f"表 {number}" if "表" in raw_kind or not raw_kind.isascii() else f"Table {number}"


def _extract_caption_candidates(blocks: list[_TextBlock]) -> list[_CaptionCandidate]:
    candidates: list[_CaptionCandidate] = []
    for block in blocks:
        if block.is_caption:
            continue
        text = block.text.strip()
        if not text or len(text) > 260:
            continue
        if _FRONT_MATTER_RE.search(text):
            continue
        match = _CAPTION_RE.match(text)
        if not match:
            continue
        raw_kind = match.group("kind")
        number = _normalize_number(match.group("number"))
        kind = _caption_kind(raw_kind)
        if not number:
            continue
        # 过滤正文中以“图 N / 表 N”开头的普通句子
        if _BAD_CAPTION_RE.search(text) or _BAD_CAPTION_TAIL.search(text):
            continue
        if re.search(r"[，、]", text):
            continue
        remainder = text[match.end() :].strip()
        if not remainder:
            continue
        if re.match(r"^(中|所|为|是|的|和|与|从|在)", remainder):
            continue
        lang = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
        lines = min(5, max(1, len([line for line in text.splitlines() if line.strip()])))
        block.is_caption = True
        candidates.append(
            _CaptionCandidate(
                kind=kind,
                number=number,
                label=_caption_label(kind, number, raw_kind),
                canonical=f"{kind}:{number}",
                text=text,
                bbox=block.bbox,
                lang=lang,
                lines=lines,
            )
        )
    return candidates


def _blocks_from_page(page: Any) -> list[_TextBlock]:
    blocks: list[_TextBlock] = []
    raw = page.get_text("dict")
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines = []
        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                lines.append(line_text.strip())
        if not lines:
            continue
        text = " ".join(lines)
        bbox = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
        if _FRONT_MATTER_RE.search(text):
            continue
        blocks.append(_TextBlock(text=text, bbox=bbox))
    return blocks


def _line_has_math_font(line: dict) -> bool:
    for span in line.get("spans", []):
        if _MATH_FONT_HINT.search(span.get("font", "")):
            return True
    return False


def _line_math_info(line: dict) -> tuple[str, bool, float, float]:
    spans = line.get("spans", [])
    text = "".join(span.get("text", "") for span in spans).strip()
    if not text:
        return "", False, 0.0, 0.0
    math_chars = len(_MATH_SYMBOL_RE.findall(text))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    has_font = _line_has_math_font(line)
    return text, has_font, math_chars / max(1, len(text)), cjk / max(1, len(text))


def _is_display_formula_line(line: dict) -> bool:
    text, has_font, math_ratio, cjk_ratio = _line_math_info(line)
    if not text or len(text) < 3:
        return False
    if not text.strip("0123456789 .()[]"):
        return False
    if has_font and cjk_ratio < 0.35:
        return True
    if math_ratio >= 0.12 and cjk_ratio < 0.20:
        return True
    return False


def _find_section(sections: list[SectionBlock], page: int) -> SectionBlock | None:
    matches = [
        section
        for section in sections
        if int(section.metadata.get("page_start", 0)) <= page
        <= int(section.metadata.get("page_end", 0))
    ]
    if not matches:
        return None
    # 一页可能同时包含正文和参考文献。优先取正文 section，避免因为
    # 参考文献恰好排在页尾就把整页（连同其中的图/表/公式）全部跳过。
    body = [
        section
        for section in matches
        if not bool(section.metadata.get("is_reference"))
    ]
    candidates = body or matches
    return max(
        candidates,
        key=lambda section: int(section.metadata.get("order_index", 0)),
    )


def _refs_for_key(blocks: list[_TextBlock], key: str) -> list[str]:
    refs: list[str] = []
    for block in blocks:
        if len(block.text) < 12 or block.is_caption:
            continue
        if _FRONT_MATTER_RE.search(block.text):
            continue
        if key in extract_label_keys(block.text):
            refs.append(block.text[:220])
            if len(refs) >= 2:
                break
    return refs


def _nearest_text(blocks: list[_TextBlock], anchor_bbox: tuple[float, float, float, float]) -> str:
    if not blocks:
        return ""
    ax0, ay0, ax1, ay1 = anchor_bbox
    acx, acy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
    best: tuple[float, str] | None = None
    for block in blocks:
        if len(block.text) < 16 or block.is_caption:
            continue
        bx0, by0, bx1, by1 = block.bbox
        bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
        distance = abs(acx - bcx) + abs(acy - bcy)
        if best is None or distance < best[0]:
            best = (distance, block.text[:220])
    return best[1] if best else ""


def extract_label_keys(text: str) -> set[str]:
    """从文本中抽取图/表/公式引用，返回 canonical label 集合。"""
    keys: set[str] = set()
    for regex, kind in (
        (_FIGURE_REF_RE, "figure"),
        (_TABLE_REF_RE, "table"),
        (_FORMULA_REF_RE, "formula"),
    ):
        for match in regex.finditer(text):
            number = _normalize_number(match.group(1))
            if number:
                keys.add(f"{kind}:{number}")
    return keys


def _meaningful_title(title: str) -> bool:
    if not title:
        return False
    text = title.strip()
    if not (2 <= len(text) <= 60):
        return False
    if not re.search(r"[A-Za-z\u4e00-\u9fff]", text):
        return False
    if re.fullmatch(r"[\d\s.、()（）\-]+", text):
        return False
    return True


def _make_anchor_content(
    label: str,
    caption: str,
    section_title: str,
    refs: list[str],
    kind: str,
) -> str:
    head = f"【{label}】" if kind in {"figure", "table", "formula"} else label
    parts = [f"{head}{caption}".strip()]
    if section_title:
        parts.append(f"章节：{section_title}")
    if refs:
        parts.append("正文提及：" + "；".join(refs))
    return "\n".join(parts)[:700]


def _build_visual_chunk(
    *,
    document: Document,
    section: SectionBlock | None,
    page: int,
    kind: str,
    label: str,
    labels: list[str],
    caption: str,
    anchor_text: str,
    bbox: list[float],
    page_bbox: list[float],
    asset_key: str,
    parser: str = "pymupdf_visual",
) -> Chunk:
    metadata = {
        "document_id": document.id,
        "section_id": section.id if section else "",
        "page": page,
        "paragraph_index": 0,
        "char_start": 0,
        "char_end": 0,
        "token_count": _estimate_tokens(anchor_text),
        "block_type": kind,
        "is_visual_anchor": True,
        "label": label,
        "labels": labels,
        "caption": caption,
        "bbox": bbox,
        "page_bbox": page_bbox,
        "asset_key": asset_key,
        "parser": parser,
    }
    return Chunk(
        content=anchor_text,
        source=document.source,
        metadata=metadata,
    )


def extract_visual_chunks(
    pdf_path: str,
    document: Document,
    sections: list[SectionBlock],
    *,
    dpi: int = 150,
) -> VisualExtraction:
    """抽取 PDF 视觉块并返回 visual anchor chunks 与页面图片。"""
    extraction = VisualExtraction()
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return extraction

    try:
        file_hash = document.file_hash or document.id
        for page_index in range(doc.page_count):
            page_number = page_index + 1
            page = doc[page_index]
            page_rect = tuple(float(v) for v in page.rect)
            page_bbox = list(page_rect)

            section = _find_section(sections, page_number)
            if section is not None and bool(section.metadata.get("is_reference")):
                continue

            blocks = _blocks_from_page(page)
            if not blocks:
                continue

            caption_candidates = _extract_caption_candidates(blocks)
            grouped: dict[str, list[_CaptionCandidate]] = {}
            for candidate in caption_candidates:
                grouped.setdefault(candidate.canonical, []).append(candidate)

            page_blocks: list[_TextBlock] = blocks
            pending_blocks: list[dict[str, Any]] = []

            for canonical, candidates in grouped.items():
                zh = next((c for c in candidates if c.lang == "zh"), None)
                en = next((c for c in candidates if c.lang == "en"), None)
                primary = zh or candidates[0]
                caption_parts: list[str] = []
                if zh:
                    caption_parts.append(zh.text)
                if en and en.text != (zh.text if zh else ""):
                    caption_parts.append(en.text)
                caption = "\n".join(caption_parts)[:320]
                label = primary.label
                kind = primary.kind
                visual_section = (
                    section
                    if section is not None
                    and _meaningful_title(section.section_title)
                    else None
                )
                refs = _refs_for_key(page_blocks, canonical)
                if not refs:
                    nearest = _nearest_text(
                        [block for block in page_blocks if block.bbox != primary.bbox],
                        primary.bbox,
                    )
                    if nearest:
                        refs = [nearest]
                anchor_text = _make_anchor_content(
                    label,
                    caption,
                    visual_section.section_title if visual_section else "",
                    refs,
                    kind,
                )
                asset_key = f"visual_pages/{file_hash}/{page_number}.png"
                labels = [canonical]
                pending_blocks.append(
                    {
                        "kind": kind,
                        "label": label,
                        "labels": labels,
                        "caption": caption,
                        "anchor_text": anchor_text,
                        "bbox": list(primary.bbox),
                        "page_bbox": page_bbox,
                        "asset_key": asset_key,
                        "section": visual_section,
                    }
                )

            # 公式：识别数学字体/数学符号明显的行，做一个页面级视觉块
            math_lines: list[tuple[str, tuple[float, float, float, float]]] = []
            raw = page.get_text("dict")
            for block in raw.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    if not _is_display_formula_line(line):
                        continue
                    text_arg = "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    if text_arg:
                        math_lines.append(
                            (text_arg, tuple(float(v) for v in line.get("bbox", (0, 0, 0, 0))))
                        )
            if math_lines:
                formula_text = " ".join(text for text, _ in math_lines)[:300]
                eq_numbers = []
                for text, _ in math_lines:
                    match = _EQ_NUMBER_RE.search(text)
                    if match:
                        eq_numbers.append(_normalize_number(match.group(1)))
                page_formula_keys = set()
                for block in page_blocks:
                    page_formula_keys.update(
                        key
                        for key in extract_label_keys(block.text)
                        if key.startswith("formula:")
                    )
                    for match in _CHAPTER_EQ_NUMBER_RE.finditer(block.text):
                        eq_numbers.append(_normalize_number(match.group(1)))
                eq_numbers.extend(
                    key.split(":", 1)[1] for key in sorted(page_formula_keys)
                )
                eq_numbers = list(dict.fromkeys(n for n in eq_numbers if n))
                if eq_numbers:
                    labels = [f"formula:{number}" for number in eq_numbers]
                    label = "、".join(f"公式 ({number})" for number in eq_numbers)
                else:
                    labels = []
                    label = f"公式 p{page_number}"
                context = _nearest_text(page_blocks, math_lines[0][1])
                visual_section = (
                    section
                    if section is not None
                    and _meaningful_title(section.section_title)
                    else None
                )
                anchor_text = _make_anchor_content(
                    label,
                    "公式文本：" + formula_text,
                    visual_section.section_title if visual_section else "",
                    [context] if context else [],
                    "formula",
                )
                xs0 = min(bbox[0] for _, bbox in math_lines)
                ys0 = min(bbox[1] for _, bbox in math_lines)
                xs1 = max(bbox[2] for _, bbox in math_lines)
                ys1 = max(bbox[3] for _, bbox in math_lines)
                asset_key = f"visual_pages/{file_hash}/{page_number}.png"
                pending_blocks.append(
                    {
                        "kind": "formula",
                        "label": label,
                        "labels": labels,
                        "caption": formula_text[:120],
                        "anchor_text": anchor_text,
                        "bbox": [xs0, ys0, xs1, ys1],
                        "page_bbox": page_bbox,
                        "asset_key": asset_key,
                        "section": visual_section,
                    }
                )

            if not pending_blocks:
                continue

            # 生成页面图片（同一页的多个视觉块共用）
            asset_keys = {item["asset_key"] for item in pending_blocks}
            if len(asset_keys) != 1:
                # 理论上同一页只有一个 key，保留防御
                asset_keys = {f"visual_pages/{file_hash}/{page_number}.png"}
            asset_key = next(iter(asset_keys))
            if asset_key not in extraction.page_images:
                pix = page.get_pixmap(dpi=dpi)
                extraction.page_images[asset_key] = pix.tobytes("png")

            for item in pending_blocks:
                extraction.chunks.append(
                    _build_visual_chunk(
                        document=document,
                        section=item.get("section"),
                        page=page_number,
                        kind=item["kind"],
                        label=item["label"],
                        labels=item["labels"],
                        caption=item["caption"],
                        anchor_text=item["anchor_text"],
                        bbox=item["bbox"],
                        page_bbox=item["page_bbox"],
                        asset_key=item["asset_key"],
                    )
                )
    finally:
        doc.close()

    return extraction


def link_visual_chunks(text_chunks: list[Chunk], visual_chunks: list[Chunk]) -> None:
    """在正文 chunk 的 metadata 中写入 linked_visual_ids。"""
    if not visual_chunks:
        return
    visual_by_key: dict[str, list[str]] = {}
    for chunk in visual_chunks:
        labels = chunk.metadata.get("labels") or []
        if not labels and chunk.metadata.get("label"):
            labels = []
        for key in labels:
            visual_by_key.setdefault(key, []).append(chunk.id)

    for chunk in text_chunks:
        if chunk.metadata.get("is_visual_anchor"):
            continue
        keys = extract_label_keys(chunk.content)
        linked: list[str] = []
        for key in keys:
            linked.extend(visual_by_key.get(key, []))
        linked = list(dict.fromkeys(linked))[:6]
        if linked:
            chunk.metadata["linked_visual_ids"] = linked
