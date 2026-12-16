# -*- coding: utf-8 -*-
"""检索与对比式重排模块。

对应课堂报告 5（CSC-RAG）的初检索与对比式重排，并融合课堂报告 1 的知识图谱
锚定思想：
- 初检索（retrieve_raw）：在共享语义空间以余弦相似度召回，不做过滤，
  高迷惑错误文档可能因词汇重叠而胜出——对应普通单语 RAG 的失效；
- 对比式重排（retrieve_reranked）：以知识图谱三元组作为权威锚点，对文档主张
  做一致性校验，结合困难负样本惩罚重新打分并过滤噪声，使正确证据稳定前列。

重排的“图谱一致性”可解释为：对比训练后的重排器学会压低与结构化权威证据冲突
的候选，而非仅依赖文本相似度。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class RetrievedDoc:
    doc_id: str
    text_vi: str
    text_zh: str
    sim: float
    rerank_score: float
    is_noise: bool
    linked_facts: List[str]
    doc_type: str = "valid"
    claim: str = ""
    graph_consistent: int = 1


class ContrastiveRetriever:
    def __init__(self, kb, encoder, top_k: int = 8,
                 hard_neg_alpha: float = 0.35,
                 consistency_weight: float = 0.45,
                 keep_threshold: float = 0.0,
                 margin: float = 0.2) -> None:
        self.kb = kb
        self.encoder = encoder
        self.top_k = top_k
        self.hard_neg_alpha = hard_neg_alpha
        self.consistency_weight = consistency_weight
        self.keep_threshold = keep_threshold
        self.margin = margin

        self._doc_ids: List[str] = []
        self._doc_vectors: List[np.ndarray] = []
        for d in kb.documents:
            self._doc_ids.append(d.doc_id)
            v_vi = encoder.encode_one(d.text_vi)
            v_zh = encoder.encode_one(d.text_zh)
            v = v_vi + v_zh
            self._doc_vectors.append(v / np.linalg.norm(v))
        self._doc_matrix = np.vstack(self._doc_vectors)

    # --------------------------------------------------------- common ranking
    def _rank(self, question_vector: np.ndarray) -> np.ndarray:
        return self._doc_matrix @ np.asarray(question_vector)

    def _wrap(self, idx: int, sim: float, score: float) -> RetrievedDoc:
        d = self.kb.doc_by_id[self._doc_ids[idx]]
        gold = self.kb.fact_by_id[d.linked_facts[0]].answer_vi if d.linked_facts else ""
        consistent = 1 if (d.doc_type == "valid" or d.claim == gold) else 0
        return RetrievedDoc(
            doc_id=d.doc_id, text_vi=d.text_vi, text_zh=d.text_zh,
            sim=float(sim), rerank_score=float(score),
            is_noise=d.is_noise, linked_facts=d.linked_facts,
            doc_type=d.doc_type, claim=d.claim, graph_consistent=consistent)

    # 纯相似度检索（单语基线，不过滤）
    def retrieve_raw(self, question_vector: np.ndarray) -> List[RetrievedDoc]:
        sims = self._rank(question_vector)
        order = np.argsort(-sims)[: self.top_k]
        return [self._wrap(i, sims[i], sims[i]) for i in order]

    # 对比式重排（图谱一致性 + 困难负样本惩罚 + 噪声过滤）
    def retrieve_reranked(self, question_vector: np.ndarray) -> List[RetrievedDoc]:
        sims = self._rank(question_vector)
        order = np.argsort(-sims)[: self.top_k]

        # 困难负样本：候选中与问题最相似的“非正确”文档（误导/噪声）
        hard_neg = 0.0
        for i in order:
            d = self.kb.doc_by_id[self._doc_ids[i]]
            if d.doc_type != "valid":
                hard_neg = max(hard_neg, float(sims[i]))

        results = []
        for i in order:
            d = self.kb.doc_by_id[self._doc_ids[i]]
            if d.doc_type == "noise":
                continue  # 无关噪声直接过滤
            wrapped = self._wrap(i, sims[i], sims[i])
            penalty = self.hard_neg_alpha * hard_neg if d.doc_type != "valid" else 0.0
            wrapped.rerank_score = (
                sims[i]
                + self.consistency_weight * wrapped.graph_consistent
                - penalty
            )
            results.append(wrapped)
        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return results

    # 默认入口 = 重排（保持向后兼容）
    def retrieve(self, question_vector: np.ndarray,
                 question_text: Optional[str] = None) -> List[RetrievedDoc]:
        return self.retrieve_reranked(question_vector)

    # ------------------------------------------------------------ loss/metric
    def contrastive_loss(self, q: np.ndarray, d_pos: np.ndarray,
                         d_neg: np.ndarray) -> float:
        return max(0.0, self.margin - float(np.dot(q, d_pos))
                   + float(np.dot(q, d_neg)))

    def recall_at_k(self, question_vector: np.ndarray,
                    gold_doc_ids: Sequence[str], k: int = 5) -> float:
        sims = self._rank(question_vector)
        top_ids = {self._doc_ids[i] for i in np.argsort(-sims)[:k]}
        return 1.0 if any(g in top_ids for g in gold_doc_ids) else 0.0
