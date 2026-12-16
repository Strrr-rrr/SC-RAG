# -*- coding: utf-8 -*-
"""答案生成模块。

对应课堂报告 5（CSC-RAG）中“以抽取式与模板化方式模拟大语言模型生成”的部分：
- native_generate：模拟无检索的原生大模型，按设定幻觉率从干扰项中自信地输出错误答案；
- evidence_generate：基于检索证据抽取主张实体，生成证据约束答案；
- format_answer：以越南语模板把实体包装为自然语言回答。

生产环境可将本模块替换为真实 LLM 调用，检索、重排、校验接口保持不变。
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence


class AnswerGenerator:
    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng or random.Random(42)

    # ------------------------------------------------------------ native LLM
    def native_generate(self, fact, hallucination_rate: float = 0.386) -> str:
        """模拟原生大模型：无外部证据时以 hallucination_rate 概率产生幻觉。"""
        if self.rng.random() < hallucination_rate and fact.distractors:
            return self.rng.choice(fact.distractors)
        return fact.answer_vi

    # --------------------------------------------------------- evidence-based
    def evidence_generate(self, fact, retrieved_docs: Sequence) -> str:
        """证据约束生成：抽取排序第一文档的主张实体。

        若 top1 为正确文档则答案正确；若高迷惑错误文档排第一，则模型被误导、
        产生事实幻觉。无可用文档时退化为对干扰项的猜测。
        """
        if retrieved_docs:
            top = retrieved_docs[0]
            claim = getattr(top, "claim", "") or top.text_vi
            return claim
        if fact.distractors:
            return self.rng.choice(fact.distractors)
        return fact.answer_vi

    # ---------------------------------------------------------------- format
    def format_answer(self, answer_entity: str, fact, lang: str = "vi") -> str:
        if lang == "vi":
            return f"{fact.relation_vi.capitalize()} của {fact.subject_vi} là {answer_entity}."
        return f"{fact.subject_zh}的{fact.relation_zh}是{answer_entity}。"
