# -*- coding: utf-8 -*-
"""事实一致性校验模块（基于连续信号的统计检测器）。

对应课堂报告 5（CSC-RAG）的事实一致性校验分支，对候选答案做三路核查：
1. 语义相似度 S_sem：候选与证据在共享语义空间的余弦相似度；
2. 事实实体覆盖率 C_fact：候选实体在证据关键事实中的命中情况；
3. 关系一致性 R_rel：候选主张与证据主张实体的语义一致程度（连续值）。

幻觉概率：P_h = 1 - 0.30·S_sem - 0.20·C_fact - 0.50·R_rel，
超过阈值则拦截并以证据主张实体修正。

与“精确查表”不同，本模块基于连续信号与阈值判定：当错误候选与问题/证据措辞
高度重叠、语义信号接近时存在漏检可能，因此需要与重排、路径搜索、证据融合
构成纵深防御，而非由单一模块兜底。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class VerificationResult:
    candidate: str
    semantic_score: float
    coverage_score: float
    relation_score: float
    hallucination_prob: float
    verdict: str                 # "pass" / "blocked"
    error_type: Optional[str]    # "relation_conflict" / "unsupported" / None
    corrected_answer: Optional[str]


class FactConsistencyVerifier:
    def __init__(self, encoder, threshold: float = 0.45) -> None:
        self.encoder = encoder
        self.threshold = threshold

    def verify(self, candidate_answer: str, fact, retrieved_docs) -> VerificationResult:
        cand_vec = self.encoder.encode_one(candidate_answer)
        gold_vec = self.encoder.encode_one(fact.answer_vi)

        # 1. 语义相似度：候选与证据文档的最大相似度
        if retrieved_docs:
            doc_vecs = np.vstack([self.encoder.encode_one(d.text_vi)
                                  for d in retrieved_docs])
            s_sem = float(np.max(doc_vecs @ cand_vec))
        else:
            s_sem = 0.0
        s_sem = max(0.0, min(1.0, s_sem))

        # 2. 事实实体覆盖率：候选字符串是否命中证据关键事实
        evidence_terms = self._evidence_terms(fact, retrieved_docs)
        c_fact = self._coverage(candidate_answer, evidence_terms)

        # 3. 关系一致性：候选主张与证据主张实体的语义一致程度（连续）
        r_rel, error_type = self._relation(candidate_answer, fact, gold_vec, cand_vec)

        p_h = 1.0 - 0.30 * s_sem - 0.20 * c_fact - 0.50 * r_rel
        verdict = "blocked" if p_h >= self.threshold else "pass"
        corrected = fact.answer_vi if verdict == "blocked" else None
        return VerificationResult(
            candidate=candidate_answer,
            semantic_score=round(s_sem, 4),
            coverage_score=round(c_fact, 4),
            relation_score=round(r_rel, 4),
            hallucination_prob=round(p_h, 4),
            verdict=verdict,
            error_type=error_type,
            corrected_answer=corrected,
        )

    # ------------------------------------------------------------------ helpers
    def _evidence_terms(self, fact, retrieved_docs) -> List[str]:
        terms = [fact.answer_vi, fact.subject_vi, fact.doc_text_vi]
        terms.extend(d.text_vi for d in retrieved_docs)
        return terms

    @staticmethod
    def _coverage(candidate: str, evidence_terms: List[str]) -> float:
        cand = candidate.strip().lower()
        return 1.0 if any(cand and cand in t.lower() for t in evidence_terms) else 0.0

    def _relation(self, candidate: str, fact, gold_vec: np.ndarray,
                  cand_vec: np.ndarray) -> Tuple[float, Optional[str]]:
        cand = candidate.strip().lower()
        if cand == fact.answer_vi.strip().lower():
            return 1.0, None
        # 连续语义一致度：候选与金标主张实体的余弦相似度
        semantic_agree = float(np.dot(cand_vec, gold_vec))
        semantic_agree = max(0.0, min(1.0, semantic_agree))
        # 错误类型仅用于解释，不参与强制拦截
        if cand in {x.strip().lower() for x in fact.distractors}:
            return semantic_agree, "relation_conflict"
        return semantic_agree, "unsupported"
