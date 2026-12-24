"""构建 v2 评估集：chunk/page 级真值、去标题化、域内近似无答案。

用法：
  python scripts/build_eval_v2.py --stage prepare
  python scripts/build_eval_v2.py --stage singles
  python scripts/build_eval_v2.py --stage comparisons
  python scripts/build_eval_v2.py --stage nearmiss
  python scripts/build_eval_v2.py --stage assemble

生成结果会增量写入 data/eval/v2_*_cache.jsonl，脚本可重复运行并从断点继续。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from knowresearch.bootstrap import (
    build_embedding,
    build_llm,
    build_production_document_store,
    build_production_fulltext_store,
    build_production_vector_store,
)
from knowresearch.core.retrieval.retriever import Retriever
from knowresearch.evaluation import load_eval_cases, validate_eval_cases

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
PLAN_PATH = EVAL_DIR / "v2_plan.json"
SINGLE_CACHE = EVAL_DIR / "v2_single_cache.jsonl"
COMPARE_CACHE = EVAL_DIR / "v2_comparison_cache.jsonl"
NEARMISS_CACHE = EVAL_DIR / "v2_nearmiss_cache.jsonl"
FINAL_PATH = EVAL_DIR / "qa_set_v2.jsonl"
STATS_PATH = EVAL_DIR / "v2_stats.json"

REVIEW_TITLES = {
    "物理信息神经网络的应用与研究进展_刘肖廷.pdf",
    "面向流体力学的物理神经网络综述_田松岩.pdf",
    "水下无人航行器多目标优化设计研究进展_吴昌脉.pdf",
    "国外大型无人水下航行器发展综述_钟宏伟.pdf",
    "基于物理信息神经网络的金属多轴疲劳寿命预测进展_张颛利.pdf",
    "基于物理信息神经网络的非均质材料力学研究进展_林从建.pdf",
    "基于神经算子与类物理信息神经网络智能求解新进展_李道伦.pdf",
    "无人潜航器发展历程及运用优势研究_陈昭.pdf",
    "水下无人航行器编队协同搜索研究综述_王中.pdf",
    "人工智能加速科学仿真、设计、控制和发现_吴泰霖.pdf",
}

EXTRA_DOCS = [
    "大功率射频感性耦合负氢离子源的三维流体力学数值模拟研究_王英杰.pdf",
    "基于确定性及稳健性优化的水下航行器外形减阻研究_张笑龙.pdf",
    "低气压射频感性耦合等离子体源的三维快速流体模拟研究_赵明亮.pdf",
    "基于PINN的细长体飞行器气动特性预测研究_王康晋.pdf",
    "考虑多约束条件的舰船航行姿态自适应控制算法_刘洋.pdf",
    "面向使命的无人水下航行器自适应行为控制方法研究_孙雷.pdf",
    "基于CPM-YOLO的道路头盔检测方法_强浩南.pdf",
    "水下航行器流噪声特性数值计算研究_李闯.pdf",
]

# 这些文档的单文档题用英文提问，测试跨语言检索；英文文档的单文档题用中文提问。
CROSS_LANG_DOCS = {
    "基于PINN的细长体飞行器气动特性预测研究_王康晋.pdf",
    "基于确定性及稳健性优化的水下航行器外形减阻研究_张笑龙.pdf",
    "舵型参数对襟翼舵升力特性影响的数值计算研究_杨立.pdf",
    "低气压射频感性耦合等离子体源的三维快速流体模拟研究_赵明亮.pdf",
    "基于CPM-YOLO的道路头盔检测方法_强浩南.pdf",
}

COMPARE_PAIRS = [
    (
        "基于PINN的细长体飞行器气动特性预测研究_王康晋.pdf",
        "基于物理信息神经网络的通用网格生成方法_张浩轩.pdf",
        "PINN 在飞行器气动预测与网格生成中的建模重点",
    ),
    (
        "基于时间权重的物理信息神经网络求解非稳态偏微分方程_韦昌.pdf",
        "基于并行重采样物理信息神经网络的二维和三维流体动力学模拟_苟志勇.pdf",
        "两种 PINN 改进策略的侧重点",
    ),
    (
        "基于物理信息神经网络的金属多轴疲劳寿命预测进展_张颛利.pdf",
        "基于物理信息神经网络的非均质材料力学研究进展_林从建.pdf",
        "PINN 在力学领域两类综述的侧重点",
    ),
    (
        "基于神经算子与类物理信息神经网络智能求解新进展_李道伦.pdf",
        "基于物理信息神经网络的高维数据预测方法及其应用研究_王岩.pdf",
        "求解类方法与高维数据预测方法的差异",
    ),
    (
        "基于确定性及稳健性优化的水下航行器外形减阻研究_张笑龙.pdf",
        "海底对无人水下航行器水动力性能的影响_李鹏.pdf",
        "UUV 减阻优化与水动力环境效应研究的差异",
    ),
    (
        "水下无人航行器多目标优化设计研究进展_吴昌脉.pdf",
        "水下无人航行器编队协同搜索研究综述_王中.pdf",
        "UUV 优化设计与编队协同搜索的研究目标差异",
    ),
    (
        "潜艇近水面航行兴波特征研究_邱云明.pdf",
        "深海载人潜水器上浮姿态水动力特性分析_王杉.pdf",
        "潜艇近水面与深海潜水器上浮的水动力研究差异",
    ),
    (
        "舵型参数对襟翼舵升力特性影响的数值计算研究_杨立.pdf",
        "襟翼参数对襟翼舵水动力特性的影响_左财宝.pdf",
        "舵型参数与襟翼参数对襟翼舵性能的考察重点",
    ),
    (
        "基于CPM-YOLO的道路头盔检测方法_强浩南.pdf",
        "基于改进YOLOv8n的液晶屏Mura缺陷检测_陈顺龙.pdf",
        "两类 YOLO 改进思路的差异",
    ),
    (
        "低气压射频感性耦合等离子体源的三维快速流体模拟研究_赵明亮.pdf",
        "大功率射频感性耦合负氢离子源的三维流体力学数值模拟研究_王英杰.pdf",
        "两类射频等离子体源三维模拟的建模重点",
    ),
    (
        "基于物理信息神经网络的水库调度研究_王飞龙.pdf",
        "物理信息神经网络驱动的井筒温度场求解方法_刘雪琪.pdf",
        "PINN 在两类工程场景中的应用建模差异",
    ),
]

OUT_OF_DOMAIN = [
    ("od-01", "知识库里有没有关于量子计算错误纠正的论文？"),
    ("od-02", "知识库里有没有关于火星探测器着陆的论文？"),
    ("od-03", "知识库里有没有讨论股票预测的论文？"),
    ("od-04", "知识库里有没有关于古代罗马历史的资料？"),
    ("od-05", "请介绍一种家庭菜谱。"),
]

# criteria 为“同义词组”列表：每个组内任一关键词出现即视为命中该组。
NEAR_MISS = [
    ("nm-01", "知识库里有没有把物理信息神经网络用于股票价格预测的论文？",
     [["PINN", "物理信息神经网络"], ["股票", "股价", "股票价格"]]),
    ("nm-02", "有没有论文用物理信息神经网络预测船舶螺旋桨的空化噪声？",
     [["PINN", "物理信息神经网络"], ["空化", "空泡"]]),
    ("nm-03", "有没有论文用强化学习训练水下无人航行器编队？",
     [["强化学习", "reinforcement learning"], ["编队"]]),
    ("nm-04", "有没有论文用 Transformer 预测水下航行器的水动力性能？",
     [["Transformer"], ["水下", "航行器"]]),
    ("nm-05", "有没有论文用 YOLO 检测输电线路的绝缘子缺陷？",
     [["YOLO", "YOLOv8", "YOLOv5", "RT-DETR"], ["绝缘子"]]),
    ("nm-06", "有没有论文用图神经网络预测水下航行器的水动力性能？",
     [["图神经网络", "GNN"], ["水下", "航行器"]]),
    ("nm-07", "有没有论文研究风电机组叶片的裂纹检测？",
     [["风电机组", "风电"], ["裂纹"]]),
    ("nm-08", "有没有论文研究船舶襟翼舵伺服系统的故障诊断？",
     [["襟翼舵", "舵"], ["故障诊断"]]),
    ("nm-09", "有没有论文把等离子体推进器用于水下航行器？",
     [["等离子体"], ["水下", "航行器"]]),
    ("nm-10", "有没有论文研究水下无人航行器通信中断后的自主返航？",
     [["通信中断"], ["返航", "自主返航"]]),
    ("nm-11", "有没有论文研究水下航行器的锂离子电池热管理？",
     [["锂电池", "锂离子电池", "锂离子"], ["热管理", "热失控"]]),
    ("nm-12", "有没有论文研究水下航行器的超导推进电机？",
     [["超导"], ["推进电机", "推进器", "电机"]]),
    ("nm-13", "有没有论文用大语言模型做论文查重？",
     [["大语言模型", "LLM"], ["查重"]]),
    ("nm-14", "有没有论文研究深海载人潜水器的万米海试结构疲劳？",
     [["深海载人潜水器"], ["万米"]]),
    ("nm-15", "有没有论文研究船舶 LNG 燃料的碳排放？",
     [["LNG", "液化天然气"], ["碳排放"]]),
    ("nm-16", "有没有论文用 PINN 求解火箭发动机燃烧不稳定性？",
     [["PINN", "物理信息神经网络"], ["火箭", "燃烧不稳定性"]]),
    ("nm-17", "有没有论文用知识图谱做科研文献推荐？",
     [["知识图谱"], ["推荐"]]),
    ("nm-18", "有没有论文把 PINN 用于桥梁结构健康监测？",
     [["PINN", "物理信息神经网络"], ["桥梁"]]),
]

BAD_SECTION = re.compile(r"参考文献|致谢|目录|附录|References|Acknowledg", re.I)
FRONT_MATTER = ("收稿日期", "基金项目", "作者简介", "文章编号")
GENERIC_SECTIONS = {"正文", "摘要", "Abstract", "引言", "结论", "目录", "参考文献"}
DEICTIC = re.compile(
    r"本文|该论文|这篇论文|本研究|文中|该研究|该项研究|该文|上述论文|该文献|"
    r"作者|期刊|发表|年份|页码|DOI|基金|影响因子|论文|文章|片段|"
    r"第一段|第二段|两段|上述|上文|前文|一段材料|另一段材料|材料A|材料B|"
    r"上面提到的|前面提到"
)
ACRONYMS = re.compile(
    r"(?<![A-Za-z0-9])(PINN|UUV|YOLO[A-Za-z0-9-]*|TSK|ANFIS|GPU|SPH|LSTM|"
    r"RT-DETR|DETR|CNN|RAG|LLM|GNN|Transformer|Mura|LNG)(?![A-Za-z0-9])"
)

SYSTEM_PROMPT = (
    "你是严谨的科研论文问答评测集编写者。只输出一个 JSON 对象，"
    "不要输出 Markdown 代码块、解释或额外文字。"
)


def _load_corpus():
    doc_store = build_production_document_store()
    docs = {d.id: d for d in doc_store.list_documents()}
    sections = {s.id: s for d in docs.values() for s in doc_store.get_sections(d.id)}
    chunks = build_production_vector_store().list_all()
    return docs, sections, chunks


def _split_title(file_name: str) -> tuple[str, str]:
    stem = file_name.rsplit(".", 1)[0]
    match = re.match(r"^(.+)_([\u4e00-\u9fff]{2,4})$", stem)
    if match:
        return match.group(1), match.group(2)
    return stem, ""


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-—:：，,。.、;；()（）\[\]【】]+", "", text).lower()


def _cjk_ratio(text: str) -> float:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) / max(1, len(text))


def _sentence_marks(text: str) -> int:
    return len(re.findall(r"[。！？!?]|(?<!\d)\.(?!\d)", text))


def _digits_ratio(text: str) -> float:
    return len(re.findall(r"\d", text)) / max(1, len(text))


def _is_english_doc(file_name: str) -> bool:
    return _cjk_ratio(file_name) < 0.1


def _score_chunk(record, doc, section) -> float:
    text = record.content.strip()
    title = doc.file_name
    score = max(0.0, 1.0 - abs(len(text) - 380) / 300.0)
    if 280 <= len(text) <= 480:
        score += 1.0
    section_title = section.section_title.strip()
    if (
        section_title
        and len(section_title) >= 2
        and section_title not in GENERIC_SECTIONS
        and not re.fullmatch(r"[\W\d_]+", section_title)
    ):
        score += 1.2
    cues = len(
        re.findall(
            r"提出|采用|构建|设计|实验|结果|表明|验证|对比|方法|模型|算法|系统|"
            r"分析|研究|预测|控制|优化|分类|综述|进展|现状|应用",
            text,
        )
    )
    score += min(1.5, 0.15 * cues)
    if title in REVIEW_TITLES:
        if re.search(r"综述|进展|现状|分类|应用|展望|发展", section_title):
            score += 0.8
    else:
        page = record.metadata.get("page", 0)
        if page >= 3:
            score += 0.4
        elif page <= 2:
            score -= 0.4
    if text.count("图") + text.count("表") >= 4:
        score -= 0.4
    if _digits_ratio(text) > 0.15:
        score -= 0.4
    math_ratio = len(
        re.findall(
            r"[=+×÷∑∫√∂∇αβγδεζηθικλμνξπρστυφχψω∞≤≥≈∼∈∉⊂⊃∩∪→←↔]",
            text,
        )
    ) / max(1, len(text))
    score -= min(1.5, math_ratio * 10)
    if "式中" in text:
        score -= 0.5
    return score


def _is_good_chunk(record, doc, section) -> bool:
    if section is None:
        return False
    text = record.content.strip()
    if section.metadata.get("is_reference"):
        return False
    if BAD_SECTION.search(section.section_title) or BAD_SECTION.search(text[:80]):
        return False
    if section.page_start != section.page_end:
        return False
    if record.metadata.get("page", 0) <= 0:
        return False
    if not (220 <= len(text) <= 520):
        return False
    if re.search(r"\[(?:J|M|C|D|R|N|S|P|EB/OL|Z|A|G)\]", text):
        return False
    if _cjk_ratio(text) < 0.25 and len(re.findall(r"[A-Za-z]{4,}", text)) < 20:
        return False
    if _sentence_marks(text) < 2:
        return False
    if len(re.findall(r"\[\d+\]", text)) >= 2:
        return False
    if _digits_ratio(text) > 0.30:
        return False
    core, author = _split_title(doc.file_name)
    normalized = _norm(text)
    if core and _norm(core) in normalized:
        return False
    if author and author in text:
        return False
    if any(marker in text for marker in FRONT_MATTER):
        return False
    return True


def _candidate(record, doc, section, score: float) -> dict:
    return {
        "chunk_id": record.id,
        "doc_id": doc.id,
        "doc_title": doc.file_name,
        "page": record.metadata.get("page", 0),
        "section_title": section.section_title if section else "",
        "content": record.content,
        "score": round(score, 4),
    }


def _build_plan() -> dict:
    docs, sections, chunks = _load_corpus()
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for record in chunks:
        doc = docs.get(record.metadata.get("document_id"))
        if doc is None:
            continue
        section = sections.get(record.metadata.get("section_id"))
        if not _is_good_chunk(record, doc, section):
            continue
        by_doc[doc.id].append(_candidate(record, doc, section, _score_chunk(record, doc, section)))
    for items in by_doc.values():
        items.sort(key=lambda item: (-item["score"], item["page"], item["chunk_id"]))

    available = {docs[doc_id].file_name: docs[doc_id] for doc_id in by_doc}
    missing = sorted(
        d.file_name for d in docs.values() if d.file_name not in available
    )

    singles = []
    for file_name in sorted(available):
        doc = available[file_name]
        cands = by_doc[doc.id]
        review = file_name in REVIEW_TITLES
        question_language = "en" if file_name in CROSS_LANG_DOCS else "zh"
        tags = []
        if question_language == "en":
            tags.append("cross_language")
        if _is_english_doc(file_name) and question_language == "zh":
            tags.append("cross_language")
        singles.append(
            {
                "plan_id": f"single-{len(singles) + 1:03d}",
                "source": "single",
                "doc_id": doc.id,
                "doc_title": file_name,
                "category_hint": "survey" if review else "auto",
                "question_language": question_language,
                "tags": tags,
                "candidates": cands[:4],
            }
        )

    extras = []
    for file_name in EXTRA_DOCS:
        doc = available.get(file_name)
        if doc is None:
            continue
        cands = by_doc[doc.id][1:5]
        if not cands:
            continue
        question_language = "zh"
        tags = ["cross_language"] if _is_english_doc(file_name) else []
        extras.append(
            {
                "plan_id": f"extra-{len(extras) + 1:03d}",
                "source": "extra",
                "doc_id": doc.id,
                "doc_title": file_name,
                "category_hint": "auto",
                "question_language": question_language,
                "tags": tags,
                "candidates": cands,
            }
        )

    comparisons = []
    for index, (title_a, title_b, focus) in enumerate(COMPARE_PAIRS, start=1):
        doc_a = available.get(title_a)
        doc_b = available.get(title_b)
        if doc_a is None or doc_b is None:
            continue
        comparisons.append(
            {
                "pair_id": f"cmp-{index:02d}",
                "focus": focus,
                "a": {
                    "doc_title": title_a,
                    "candidates": by_doc[doc_a.id][:3],
                },
                "b": {
                    "doc_title": title_b,
                    "candidates": by_doc[doc_b.id][:3],
                },
            }
        )

    plan = {
        "singles": singles,
        "extras": extras,
        "comparisons": comparisons,
        "out_of_domain": [
            {"id": item_id, "question": question}
            for item_id, question in OUT_OF_DOMAIN
        ],
        "near_miss": [
            {"id": item_id, "question": question, "criteria": criteria}
            for item_id, question, criteria in NEAR_MISS
        ],
        "missing_docs": missing,
    }
    return plan


def _write_plan(plan: dict) -> None:
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_cache(path: Path) -> list[dict]:
    entries: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
    return entries


def _append_cache(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        file.flush()


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("JSON 不是对象")
    return value


def _call_json(llm, system: str, user: str, temperature: float = 0.3) -> dict:
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            text = llm.generate_with_messages(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=1200,
            )
            return _parse_json(text)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM JSON 调用失败: {last_exc}")


def _lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    best = 0
    for char in a:
        current = [0] * (len(b) + 1)
        for index, other in enumerate(b, start=1):
            if char == other:
                current[index] = previous[index - 1] + 1
                best = max(best, current[index])
        previous = current
    return best


def _title_leak(question: str, doc_title: str) -> str:
    core, author = _split_title(doc_title)
    if author and author in question:
        return f"包含作者名 {author}"
    if core and core in question:
        return "包含完整论文标题"
    question_norm = _norm(question)
    core_norm = _norm(core)
    if core_norm and core_norm in question_norm:
        return "包含完整论文标题（忽略空格/标点）"
    overlap = _lcs_length(question_norm, core_norm)
    if overlap >= 18 and overlap / max(1, len(core_norm)) >= 0.5:
        return f"与标题的重叠片段过长（{overlap} 字）"
    return ""


def _language_ok(question: str, language: str) -> bool:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", question))
    letters = len(re.findall(r"[A-Za-z]", question))
    if language == "en":
        return letters >= 20 and letters > cjk * 3
    return cjk > 0 and user_language_is_chinese(question)


def user_language_is_chinese(question: str) -> bool:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", question))
    return cjk >= 4


def _question_errors(question: str, language: str, titles: list[str]) -> list[str]:
    errors = []
    question = question.strip()
    if not (8 <= len(question) <= 220):
        errors.append("问题长度不合适")
    if "\n" in question:
        errors.append("问题包含换行")
    looks_like_query = question.endswith(("?", "？")) or re.search(
        r"请|比较|对比|说明|分析|分别|如何|为什么|哪些|什么|是否|多少|怎样|哪",
        question,
    )
    if not looks_like_query:
        errors.append("问题不像提问")
    if DEICTIC.search(question):
        errors.append("问题包含依赖上下文的指代或元信息")
    if not _language_ok(question, language):
        errors.append("问题语言不符合要求")
    for title in titles:
        leak = _title_leak(question, title)
        if leak:
            errors.append(f"标题泄露: {leak}")
    return errors


def _bigrams(text: str) -> set[str]:
    normalized = _norm(text)
    return {
        normalized[index : index + 2]
        for index in range(max(0, len(normalized) - 1))
    }


def _locate_quote(
    content: str,
    raw_quote: str,
    keywords: list[str],
    reference_answer: str = "",
) -> str:
    """从片段中挑出最能支撑答案的一句话。"""
    collapsed = re.sub(r"\s+", " ", content).strip()
    sentences = [
        part.strip()
        for part in re.split(
            r"(?<=[。！？!?;；])|(?<!\d)\.(?!\d)",
            collapsed,
        )
        if part.strip()
    ]
    if not sentences:
        return collapsed[:220] if len(collapsed) >= 20 else ""

    answer_grams = _bigrams(reference_answer)
    raw_norm = _norm(raw_quote)
    clean_keywords = [keyword for keyword in keywords if keyword]

    def score(sentence: str) -> float:
        sentence_norm = _norm(sentence)
        overlap = len(_bigrams(sentence) & answer_grams) / max(1, len(answer_grams))
        hits = sum(
            1
            for keyword in clean_keywords
            if keyword in sentence or _norm(keyword) in sentence_norm
        )
        raw_bonus = (
            1.0
            if raw_norm
            and len(raw_norm) >= 12
            and (raw_norm in sentence_norm or raw_norm[:12] in sentence_norm)
            else 0.0
        )
        return 2.0 * overlap + 0.8 * hits + raw_bonus + min(0.3, len(sentence) / 1000)

    best = max(sentences, key=score)
    if len(best) > 220:
        best = best[:220]
    if len(best) < 20 and len(sentences) > 1:
        position = sentences.index(best)
        if position + 1 < len(sentences):
            best = f"{best} {sentences[position + 1]}".strip()[:220]
    return best


def _single_prompt(candidate: dict, plan_item: dict) -> tuple[str, str]:
    doc_title = candidate["doc_title"]
    category_hint = plan_item["category_hint"]
    if category_hint == "survey":
        category_desc = "survey（综述/研究进展类问题，题型必须返回 survey）"
    else:
        category_desc = "请从 factual、method 中选择一个更贴合片段的题型（不要返回 survey）"
    language_desc = "英文（English）" if plan_item["question_language"] == "en" else "中文"
    user = f"""请根据下面这段论文原文，设计一道可用于检索增强问答（RAG）评测的问题。

【题型】{category_desc}
【提问语言】{language_desc}
【论文标题（仅供理解上下文，禁止在问题中出现）】{doc_title.rsplit('.', 1)[0]}
【论文片段】
{candidate['content']}

要求：
1. 问题必须只依据上面的片段就能得到明确、唯一的答案，不能依赖片段之外的信息。
2. 问题必须自包含：禁止出现“本文”“该论文”“这篇论文”“本研究”“文中”“该研究”“作者”“片段”等需要上下文才能理解的指代；用领域概念说清楚所问的对象。
3. 禁止在问题中出现论文标题、作者姓名、期刊名、年份、页码，也不要整句照抄标题；不要用“某方法面临哪些问题/主要研究什么”这类复述标题的元问题。
4. 问题要像真实用户会问的问题，并包含片段中足以把答案锁定在该论文的具体细节（对象、参数、指标、模型名、实验条件等），避免同类论文都能回答的宽泛问题。
5. 如果片段是公式/表格/乱码，或不足以支撑一道明确的问题，请返回 {{"skip": true, "reason": "..."}}。
6. 参考答案只用 1-3 句话，必须能在片段中找到依据。
7. evidence_quote 必须是上面片段中的一个连续子串（20-180 字），用来支撑答案。
8. keywords 给出 2-5 个用于核验的关键词或短语。

请返回 JSON：
{{"skip": false, "category": "factual 或 method 或 survey", "question": "...", "reference_answer": "...", "keywords": ["..."], "evidence_quote": "..."}}"""
    return SYSTEM_PROMPT, user


def _verify_single_prompt(question: str, content: str, reference_answer: str) -> str:
    return f"""请作为严格的数据审核员，判断下面这道题是否适合作为 RAG 评测样本。

【问题】
{question}
【片段（唯一可用证据）】
{content}
【模型给出的参考答案】
{reference_answer}

请判断：
1. answerable：仅凭片段能否明确、唯一地回答这个问题？问题需要片段之外的全文信息或本身含糊时，判 false。
2. self_contained：问题是否不依赖“本文/该论文/本研究”等上下文指代，且没有包含论文标题、作者、期刊等元信息？
3. answer_supported：参考答案是否完全由片段支持，没有添加片段外的信息？

只输出 JSON：
{{"answerable": true, "self_contained": true, "answer_supported": true, "reason": "..."}}"""


def _validate_single_result(result: dict, candidate: dict, plan_item: dict) -> tuple[bool, str, dict]:
    if result.get("skip"):
        return False, f"模型跳过: {result.get('reason', '')}", {}
    question = str(result.get("question", "")).strip()
    reference_answer = str(result.get("reference_answer", "")).strip()
    keywords = result.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [keywords]
    keywords = [str(item) for item in keywords if str(item).strip()][:6]
    category = str(result.get("category", "")).strip()
    if plan_item["category_hint"] == "survey":
        if category != "survey":
            return False, "综述文档未返回 survey 题型", {}
    elif category not in {"factual", "method"}:
        return False, f"题型不合法: {category}", {}
    if not reference_answer:
        return False, "参考答案为空", {}
    errors = _question_errors(
        question, plan_item["question_language"], [candidate["doc_title"]]
    )
    if errors:
        return False, "; ".join(errors), {}
    quote = _locate_quote(
        candidate["content"],
        str(result.get("evidence_quote", "")),
        keywords,
        reference_answer,
    )
    if not quote:
        return False, "无法从片段中定位证据引文", {}
    return True, "", {
        "question": question,
        "category": category,
        "reference_answer": reference_answer,
        "keywords": keywords,
        "evidence_quote": quote,
    }


def _generate_single_candidate(llm, candidate: dict, plan_item: dict) -> dict:
    system, user = _single_prompt(candidate, plan_item)
    result = _call_json(llm, system, user, temperature=0.35)
    ok, reason, validated = _validate_single_result(result, candidate, plan_item)
    if not ok:
        return {"status": "rejected", "reason": reason}
    verify = _call_json(
        llm,
        SYSTEM_PROMPT,
        _verify_single_prompt(
            validated["question"],
            candidate["content"],
            validated["reference_answer"],
        ),
        temperature=0.0,
    )
    if not (
        verify.get("answerable") is True
        and verify.get("self_contained") is True
        and verify.get("answer_supported") is True
    ):
        return {"status": "rejected", "reason": f"审核未通过: {verify.get('reason', '')}"}
    validated["status"] = "accepted"
    validated["doc_title"] = candidate["doc_title"]
    validated["page"] = candidate["page"]
    validated["chunk_id"] = candidate["chunk_id"]
    validated["section_title"] = candidate["section_title"]
    validated["plan_id"] = plan_item["plan_id"]
    validated["source"] = plan_item["source"]
    validated["question_language"] = plan_item["question_language"]
    validated["tags"] = list(plan_item["tags"])
    validated["score"] = candidate["score"]
    return validated


def _generate_singles(plan: dict) -> None:
    llm = build_llm()
    cache = {entry["key"]: entry for entry in _load_cache(SINGLE_CACHE)}
    plan_items = plan["singles"] + plan["extras"]
    for item in plan_items:
        accepted = next(
            (
                entry
                for entry in cache.values()
                if entry.get("kind") == "single"
                and entry.get("status") == "accepted"
                and entry.get("plan_id") == item["plan_id"]
            ),
            None,
        )
        if accepted:
            print(f"[single] {item['plan_id']} already accepted: {item['doc_title']}", flush=True)
            continue
        for candidate in item["candidates"]:
            key = candidate["chunk_id"]
            if key in cache:
                entry = cache[key]
                if entry.get("status") == "rejected":
                    continue
                if entry.get("status") == "accepted":
                    # 该 chunk 已被另一个计划复用，换当前 plan 的下一个候选
                    continue
            print(f"[single] generating {item['plan_id']} | {item['doc_title']} | page {candidate['page']}", flush=True)
            try:
                result = _generate_single_candidate(llm, candidate, item)
            except Exception as exc:  # noqa: BLE001
                print(f"[single] ERROR {item['plan_id']}: {exc}", flush=True)
                raise
            entry = {
                "kind": "single",
                "key": key,
                "plan_id": item["plan_id"],
                "doc_title": item["doc_title"],
                "chunk_id": key,
                "status": result.get("status", "rejected"),
                "reason": result.get("reason", ""),
            }
            if entry["status"] == "accepted":
                entry.update(result)
            _append_cache(SINGLE_CACHE, entry)
            cache[key] = entry
            if entry["status"] == "accepted":
                print(f"[single] accepted {item['plan_id']}: {result['question']}", flush=True)
                break
            print(f"[single] rejected {item['plan_id']}: {entry['reason']}", flush=True)
        else:
            print(f"[single] FAILED {item['plan_id']} | {item['doc_title']}", flush=True)


def _compare_prompt(pair: dict, cand_a: dict, cand_b: dict) -> tuple[str, str]:
    user = f"""请根据下面两段来自不同论文的原文，设计一道对比类检索增强问答（RAG）评测题。

【对比方向（仅供参考，可调整）】{pair['focus']}
【论文标题 A（仅供理解上下文，禁止在问题中出现）】{cand_a['doc_title'].rsplit('.', 1)[0]}
【论文标题 B（仅供理解上下文，禁止在问题中出现）】{cand_b['doc_title'].rsplit('.', 1)[0]}
【片段 A】
{cand_a['content']}
【片段 B】
{cand_b['content']}

要求：
1. 问题必须同时用到 A 和 B 才能完整回答；如果只看其中一段就能回答，则不合格。
2. 问题必须自包含：禁止出现“本文”“该论文”“上述片段”“片段A/B”“两段材料”“第一段/第二段”“一段材料/另一段材料”“作者”等指代；用两个研究对象本身说清楚所问的对比，问题里只出现具体方法、对象和条件。
3. 禁止在问题中出现两篇论文的标题、作者、期刊名、年份、页码；不要整句照抄标题。
4. 参考答案 2-4 句，概括两者或它们的差异，必须由两段片段支持。
5. evidence_quote_a 和 evidence_quote_b 必须分别是 A、B 中的连续子串（20-180 字）。
6. keywords 给出 2-5 个用于核验的关键词或短语。
7. 如果片段不足以形成有意义的对比，返回 {{"skip": true, "reason": "..."}}。

请返回 JSON：
{{"skip": false, "question": "...", "reference_answer": "...", "keywords": ["..."], "evidence_quote_a": "...", "evidence_quote_b": "..."}}"""
    return SYSTEM_PROMPT, user


def _verify_compare_prompt(
    question: str, content_a: str, content_b: str, reference_answer: str
) -> str:
    return f"""请作为严格的数据审核员，判断下面这道对比题是否适合作为 RAG 评测样本。

【问题】
{question}
【片段 A】
{content_a}
【片段 B】
{content_b}
【模型给出的参考答案】
{reference_answer}

请判断：
1. answerable：结合 A、B 两段片段，能否明确回答这个问题？
2. self_contained：问题是否不依赖“本文/这两篇论文/上述片段”等上下文指代，且不含论文标题、作者、期刊等元信息？
3. answer_supported：参考答案是否完全由两段片段支持？
4. both_needed：是否必须同时使用 A 和 B 才能回答？只看其中一段就能回答时，判 false。

只输出 JSON：
{{"answerable": true, "self_contained": true, "answer_supported": true, "both_needed": true, "reason": "..."}}"""


def _validate_compare_result(
    result: dict, pair: dict, cand_a: dict, cand_b: dict
) -> tuple[bool, str, dict]:
    if result.get("skip"):
        return False, f"模型跳过: {result.get('reason', '')}", {}
    question = str(result.get("question", "")).strip()
    reference_answer = str(result.get("reference_answer", "")).strip()
    keywords = result.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [keywords]
    keywords = [str(item) for item in keywords if str(item).strip()][:6]
    if not reference_answer:
        return False, "参考答案为空", {}
    errors = _question_errors(question, "zh", [cand_a["doc_title"], cand_b["doc_title"]])
    if errors:
        return False, "; ".join(errors), {}
    quote_a = _locate_quote(
        cand_a["content"],
        str(result.get("evidence_quote_a", "")),
        keywords,
        reference_answer,
    )
    quote_b = _locate_quote(
        cand_b["content"],
        str(result.get("evidence_quote_b", "")),
        keywords,
        reference_answer,
    )
    if not quote_a or not quote_b:
        return False, "无法从任一片段中定位证据引文", {}
    return True, "", {
        "question": question,
        "category": "comparison",
        "reference_answer": reference_answer,
        "keywords": keywords,
        "evidence_quote_a": quote_a,
        "evidence_quote_b": quote_b,
    }


def _generate_comparisons(plan: dict) -> None:
    llm = build_llm()
    cache = {entry["key"]: entry for entry in _load_cache(COMPARE_CACHE)}
    for pair in plan["comparisons"]:
        accepted = next(
            (
                entry
                for entry in cache.values()
                if entry.get("kind") == "comparison"
                and entry.get("status") == "accepted"
                and entry.get("pair_id") == pair["pair_id"]
            ),
            None,
        )
        if accepted:
            print(f"[compare] {pair['pair_id']} already accepted", flush=True)
            continue
        done = False
        for cand_a in pair["a"]["candidates"]:
            if done:
                break
            for cand_b in pair["b"]["candidates"]:
                key = f"{pair['pair_id']}:{cand_a['chunk_id']}:{cand_b['chunk_id']}"
                if key in cache:
                    continue
                print(
                    f"[compare] generating {pair['pair_id']} | "
                    f"{cand_a['doc_title']}#p{cand_a['page']} vs "
                    f"{cand_b['doc_title']}#p{cand_b['page']}",
                    flush=True,
                )
                try:
                    system, user = _compare_prompt(pair, cand_a, cand_b)
                    result = _call_json(llm, system, user, temperature=0.35)
                    ok, reason, validated = _validate_compare_result(
                        result, pair, cand_a, cand_b
                    )
                    status = "rejected"
                    if ok:
                        verify = _call_json(
                            llm,
                            SYSTEM_PROMPT,
                            _verify_compare_prompt(
                                validated["question"],
                                cand_a["content"],
                                cand_b["content"],
                                validated["reference_answer"],
                            ),
                            temperature=0.0,
                        )
                        if (
                            verify.get("answerable") is True
                            and verify.get("self_contained") is True
                            and verify.get("answer_supported") is True
                            and verify.get("both_needed") is True
                        ):
                            status = "accepted"
                            validated["status"] = "accepted"
                            validated["pair_id"] = pair["pair_id"]
                            validated["a"] = {
                                "doc_title": cand_a["doc_title"],
                                "page": cand_a["page"],
                                "chunk_id": cand_a["chunk_id"],
                                "quote": validated["evidence_quote_a"],
                            }
                            validated["b"] = {
                                "doc_title": cand_b["doc_title"],
                                "page": cand_b["page"],
                                "chunk_id": cand_b["chunk_id"],
                                "quote": validated["evidence_quote_b"],
                            }
                            validated["tags"] = ["multi_doc", "comparison"]
                            result_entry = validated
                        else:
                            reason = f"审核未通过: {verify.get('reason', '')}"
                    else:
                        result_entry = {"status": "rejected", "reason": reason}
                    if status == "accepted":
                        result_entry["key"] = key
                        result_entry["kind"] = "comparison"
                        result_entry["pair_id"] = pair["pair_id"]
                        result_entry["status"] = "accepted"
                        _append_cache(COMPARE_CACHE, result_entry)
                        cache[key] = result_entry
                        print(f"[compare] accepted {pair['pair_id']}: {validated['question']}", flush=True)
                        done = True
                        break
                    entry = {
                        "kind": "comparison",
                        "key": key,
                        "pair_id": pair["pair_id"],
                        "status": "rejected",
                        "reason": reason,
                    }
                    _append_cache(COMPARE_CACHE, entry)
                    cache[key] = entry
                    print(f"[compare] rejected {pair['pair_id']}: {reason}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[compare] ERROR {pair['pair_id']}: {exc}", flush=True)
                    raise
        if not done:
            print(f"[compare] FAILED {pair['pair_id']}", flush=True)


def _support_count(chunks: list, criteria: list[list[str]]) -> int:
    count = 0
    for record in chunks:
        text = record.content.lower()
        if all(
            any(keyword.lower() in text for keyword in group)
            for group in criteria
        ):
            count += 1
    return count


def _nearmiss_judge_prompt(question: str, candidates: list[dict]) -> str:
    parts = []
    for index, item in enumerate(candidates, start=1):
        parts.append(f"[{index}] 《{item['doc_title']}》\n{item['content'][:400]}")
    corpus = "\n\n".join(parts)
    return f"""请判断下面这些从知识库检索到的片段，是否有任何一段能够直接回答该问题，或足以推出答案。

【问题】
{question}

【检索片段（可能不相关）】
{corpus}

注意：仅仅主题相关、泛泛提及某个概念，但无法回答具体问题的，判不能回答。
只输出 JSON：
{{"can_answer": false, "reason": "..."}}"""


def _verify_nearmiss(plan: dict) -> None:
    docs, sections, chunks = _load_corpus()
    vector_store = build_production_vector_store()
    retriever = Retriever(
        vector_store,
        build_production_fulltext_store(vector_store),
        build_embedding(),
    )
    llm = build_llm()
    cache = {entry["key"]: entry for entry in _load_cache(NEARMISS_CACHE)}
    for item in plan["near_miss"]:
        if item["id"] in cache:
            print(f"[nearmiss] {item['id']} cached: {cache[item['id']]['status']}", flush=True)
            continue
        support = _support_count(chunks, item["criteria"])
        print(f"[nearmiss] checking {item['id']} support_chunks={support}: {item['question']}", flush=True)
        if support > 0:
            entry = {
                "kind": "nearmiss",
                "key": item["id"],
                "status": "rejected",
                "reason": f"语料中存在同时包含条件关键词的片段 {support} 个",
                "question": item["question"],
                "support_count": support,
            }
            _append_cache(NEARMISS_CACHE, entry)
            cache[item["id"]] = entry
            continue
        try:
            retrieved = retriever.retrieve(item["question"])
            title_by_doc = {d.id: d.file_name for d in docs.values()}
            judge_candidates = [
                {
                    "doc_title": title_by_doc.get(record.metadata.get("document_id"), ""),
                    "content": record.content,
                }
                for record in retrieved
            ]
            verdict = _call_json(
                llm,
                SYSTEM_PROMPT,
                _nearmiss_judge_prompt(item["question"], judge_candidates),
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[nearmiss] ERROR {item['id']}: {exc}", flush=True)
            raise
        if verdict.get("can_answer") is False:
            entry = {
                "kind": "nearmiss",
                "key": item["id"],
                "status": "accepted",
                "question": item["question"],
                "support_count": support,
                "reason": verdict.get("reason", ""),
                "criteria": item["criteria"],
            }
        else:
            entry = {
                "kind": "nearmiss",
                "key": item["id"],
                "status": "rejected",
                "reason": f"检索片段可能可回答: {verdict.get('reason', '')}",
                "question": item["question"],
                "support_count": support,
            }
        _append_cache(NEARMISS_CACHE, entry)
        cache[item["id"]] = entry
        print(f"[nearmiss] {entry['status']} {item['id']}", flush=True)


def _difficulty(category: str, tags: list[str]) -> str:
    if "cross_language" in tags:
        return "hard"
    return {
        "factual": "easy",
        "method": "medium",
        "survey": "medium",
        "comparison": "hard",
    }.get(category, "medium")


def _assemble(plan: dict) -> None:
    single_entries = _load_cache(SINGLE_CACHE)
    compare_entries = _load_cache(COMPARE_CACHE)
    nearmiss_entries = _load_cache(NEARMISS_CACHE)

    accepted_single = {
        entry["key"]: entry
        for entry in single_entries
        if entry.get("status") == "accepted" and entry.get("kind") == "single"
    }
    accepted_compare: dict[str, dict] = {}
    for entry in compare_entries:
        if entry.get("status") == "accepted" and entry.get("kind") == "comparison":
            accepted_compare.setdefault(entry.get("pair_id", ""), entry)
    accepted_nearmiss = {
        entry["key"]: entry
        for entry in nearmiss_entries
        if entry.get("status") == "accepted"
    }

    cases: list[dict] = []
    missing_plans: list[str] = []

    for item in plan["singles"] + plan["extras"]:
        entry = None
        for candidate in item["candidates"]:
            found = accepted_single.get(candidate["chunk_id"])
            if found and found.get("plan_id") == item["plan_id"]:
                entry = found
                break
        if not entry:
            missing_plans.append(item["plan_id"])
            continue
        tags = list(entry.get("tags", []))
        tags.extend(["single_doc", "evidence_chunk"])
        if entry.get("question_language") == "en":
            tags.append("cross_language")
        if entry["category"] == "survey":
            tags.append("survey")
        if ACRONYMS.search(entry["question"]):
            tags.append("abbreviation")
        if entry.get("source") == "extra":
            tags.append("extra")
        cases.append(
            {
                "question": entry["question"],
                "category": entry["category"],
                "difficulty": _difficulty(entry["category"], tags),
                "should_answer": True,
                "expected_document_titles": [entry["doc_title"]],
                "expected_evidence": [
                    {
                        "document_title": entry["doc_title"],
                        "page": entry["page"],
                        "chunk_id": entry["chunk_id"],
                        "quote": entry["evidence_quote"],
                    }
                ],
                "expected_keywords": entry.get("keywords", []),
                "reference_answer": entry["reference_answer"],
                "tags": list(dict.fromkeys(tags)),
                "history": [],
                "notes": "v2: chunk/page 级证据；题目去标题化；单文档",
            }
        )

    for pair in plan["comparisons"]:
        entry = accepted_compare.get(pair["pair_id"])
        if not entry:
            missing_plans.append(pair["pair_id"])
            continue
        a = entry["a"]
        b = entry["b"]
        tags = ["multi_doc", "comparison"]
        if ACRONYMS.search(entry["question"]):
            tags.append("abbreviation")
        cases.append(
            {
                "question": entry["question"],
                "category": "comparison",
                "difficulty": "hard",
                "should_answer": True,
                "expected_document_titles": [a["doc_title"], b["doc_title"]],
                "expected_evidence": [
                    {
                        "document_title": a["doc_title"],
                        "page": a["page"],
                        "chunk_id": a["chunk_id"],
                        "quote": a["quote"],
                    },
                    {
                        "document_title": b["doc_title"],
                        "page": b["page"],
                        "chunk_id": b["chunk_id"],
                        "quote": b["quote"],
                    },
                ],
                "expected_keywords": entry.get("keywords", []),
                "reference_answer": entry["reference_answer"],
                "tags": tags,
                "history": [],
                "notes": "v2: chunk/page 级证据；多文档对比；题目去标题化",
            }
        )

    near_items = [item for item in plan["near_miss"] if item["id"] in accepted_nearmiss]
    for item in near_items:
        entry = accepted_nearmiss[item["id"]]
        cases.append(
            {
                "question": entry["question"],
                "category": "unanswerable",
                "difficulty": "hard",
                "should_answer": False,
                "expected_document_titles": [],
                "expected_evidence": [],
                "expected_keywords": [],
                "reference_answer": "",
                "tags": ["unanswerable", "in_domain_near_miss"],
                "history": [],
                "notes": (
                    "v2: 域内近似无答案；条件关键词在全库共现 0 次；"
                    f"检索 top10 审核不可回答（{entry.get('reason', '')}）"
                ),
            }
        )

    for item in plan["out_of_domain"]:
        cases.append(
            {
                "question": item["question"],
                "category": "unanswerable",
                "difficulty": "easy",
                "should_answer": False,
                "expected_document_titles": [],
                "expected_evidence": [],
                "expected_keywords": [],
                "reference_answer": "",
                "tags": ["unanswerable", "out_of_domain"],
                "history": [],
                "notes": "v2: 域外无答案基线，复用 v1 题面",
            }
        )

    for index, case in enumerate(cases, start=1):
        case["id"] = f"v2-{index:03d}"

    FINAL_PATH.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    loaded = load_eval_cases(FINAL_PATH)
    validate_eval_cases(loaded)
    stats = {
        "total": len(cases),
        "answerable": sum(1 for case in cases if case["should_answer"]),
        "unanswerable": sum(1 for case in cases if not case["should_answer"]),
        "dropped_plans": missing_plans,
        "by_category": _count(cases, "category"),
        "by_difficulty": _count(cases, "difficulty"),
        "tags": _tag_counts(cases),
        "answerable_with_evidence": sum(
            1 for case in cases if case["should_answer"] and case["expected_evidence"]
        ),
        "evidence_items": sum(len(case["expected_evidence"]) for case in cases),
        "near_miss_accepted": len(near_items),
    }
    STATS_PATH.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"written: {FINAL_PATH}", flush=True)


def _count(cases: list[dict], key: str) -> dict:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case[key]] = counts.get(case[key], 0) + 1
    return counts


def _tag_counts(cases: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for case in cases:
        for tag in case.get("tags", []):
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 v2 RAG 评估集")
    parser.add_argument(
        "--stage",
        choices=["prepare", "singles", "comparisons", "nearmiss", "assemble", "all"],
        default="all",
    )
    args = parser.parse_args()
    if args.stage in {"prepare", "all"}:
        plan = _build_plan()
        _write_plan(plan)
        print(
            f"plan: singles={len(plan['singles'])} extras={len(plan['extras'])} "
            f"comparisons={len(plan['comparisons'])} "
            f"near_miss={len(plan['near_miss'])}",
            flush=True,
        )
        print(f"missing docs: {len(plan['missing_docs'])}", flush=True)
        if args.stage == "prepare":
            return
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if args.stage in {"singles", "all"}:
        _generate_singles(plan)
    if args.stage in {"comparisons", "all"}:
        _generate_comparisons(plan)
    if args.stage in {"nearmiss", "all"}:
        _verify_nearmiss(plan)
    if args.stage in {"assemble", "all"}:
        _assemble(plan)


if __name__ == "__main__":
    main()
