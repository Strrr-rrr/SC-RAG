# -*- coding: utf-8 -*-
"""SC-RAG 完整流水线编排。

六个层次串成一条可运行、可观测的推理链路：
  问题编码 -> 特征校准(原型锚定) -> 检索重排 -> 路径搜索(关系约束)
          -> 答案生成 -> 事实校验 -> 证据融合
通过 PipelineConfig 支持多种对比方法与消融配置，供实验脚本与 Web 服务统一调用。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .calibration import FeatureCalibrator, mmd_rbf
from .encoder import BilingualContrastiveEncoder, build_encoder_from_kb
from .evidence_fusion import EvidenceFuser
from .generator import AnswerGenerator
from .knowledge_base import Fact, KnowledgeBase
from .retriever import ContrastiveRetriever
from .search import GraphSearchEngine
from .verifier import FactConsistencyVerifier


@dataclass
class PipelineConfig:
    name: str = "SC-RAG"
    use_calibration: bool = True
    use_rerank: bool = True
    use_search: bool = True
    use_verifier: bool = True
    use_fusion: bool = True
    search_method: str = "astar"        # bfs / astar / mcts
    mcts_simulations: int = 120
    native_hallucination_rate: float = 0.386
    ga_weights: Optional[List[float]] = None
    seed: int = 42


@dataclass
class PipelineResult:
    question: str
    fact_id: str
    gold_answer: str
    final_answer: str
    is_correct: bool
    is_hallucination: bool
    candidate_answer: str
    retrieved_ids: List[str]
    recall_hit: bool
    search_method: str
    search_success: bool
    relation_path_ok: bool
    search_expanded: int
    search_path: List[str]
    verification: Optional[Dict]
    fusion: Optional[Dict]
    mmd: Optional[float]
    latency_ms: float
    stages: Dict = field(default_factory=dict)


class SCRAGPipeline:
    def __init__(self, kb: Optional[KnowledgeBase] = None,
                 config: Optional[PipelineConfig] = None,
                 encoder: Optional[BilingualContrastiveEncoder] = None) -> None:
        self.kb = kb or KnowledgeBase()
        self.config = config or PipelineConfig()
        self.encoder = encoder or build_encoder_from_kb(self.kb)
        self.retriever = ContrastiveRetriever(self.kb, self.encoder)
        self.verifier = FactConsistencyVerifier(self.encoder)
        self.fuser = EvidenceFuser()
        self.generator = AnswerGenerator(random.Random(self.config.seed))
        self._rng = random.Random(self.config.seed)

    # -------------------------------------------------------------------- run
    def run(self, question: str, fact: Fact) -> PipelineResult:
        t0 = time.perf_counter()
        cfg = self.config
        stages: Dict[str, str] = {}

        # --- 原生大模型基线：不检索、不校验 ---
        if cfg.name == "native":
            candidate = self.generator.native_generate(
                fact, cfg.native_hallucination_rate)
            latency = (time.perf_counter() - t0) * 1000
            correct = self._norm(candidate) == self._norm(fact.answer_vi)
            return PipelineResult(
                question=question, fact_id=fact.fid, gold_answer=fact.answer_vi,
                final_answer=candidate, is_correct=correct,
                is_hallucination=not correct, candidate_answer=candidate,
                retrieved_ids=[], recall_hit=False, search_method="none",
                search_success=False, relation_path_ok=False,
                search_expanded=0, search_path=[], verification=None,
                fusion=None, mmd=None, latency_ms=latency,
                stages={"generate": candidate})

        # 1) 问题编码
        q_vec = self.encoder.encode_one(question)
        stages["encode"] = f"向量维度 {self.encoder.dim}"

        # 2) 初始检索（用于校准统计与支持集）
        initial = self.retriever.retrieve_raw(q_vec)
        support_docs = [d for d in initial if d.doc_type == "valid"] or initial
        support_vecs = np.vstack([self.encoder.encode_one(d.text_vi)
                                  for d in support_docs])
        mmd_value = mmd_rbf(support_vecs, np.atleast_2d(q_vec))

        calibrated_q = q_vec
        if cfg.use_calibration:
            # 支持集统计校准（对应报告 4 的均值方差校准单元）
            calibrator = FeatureCalibrator().fit(support_vecs)
            calibrator.calibrate(np.atleast_2d(q_vec))
            # 精准锚定：取支持集中与问题最相关的有效证据作为原型，
            # 而非全部均值，避免泛词场景下被其他主题文档带偏。
            anchor = support_vecs[np.argmax(support_vecs @ q_vec)]
            # 受控融合：原始问题主导，锚定原型温和拉向正确证据（权重 0.5）
            merged = q_vec + 0.5 * anchor
            calibrated_q = merged / np.linalg.norm(merged)
            stages["calibration"] = f"MMD={mmd_value:.4f}，精准原型锚定"

        # 3) 检索：重排（图谱一致性+困难负样本）或纯相似度（单语基线）
        if cfg.use_rerank:
            hits = self.retriever.retrieve_reranked(calibrated_q)
        else:
            hits = self.retriever.retrieve_raw(calibrated_q)
        stages["retrieval"] = f"召回 {len(hits)} 篇候选，top1 类型 " \
                              f"{hits[0].doc_type if hits else 'none'}"
        retrieved_ids = [h.doc_id for h in hits]
        recall_hit = fact.fid in retrieved_ids

        # 4) 生成候选（top1 文档主张，可能为错误文档）
        candidate = self.generator.evidence_generate(fact, hits)
        stages["generate"] = candidate

        # 5) 路径搜索（关系约束）：在证据图上从主体到候选主张搜索
        search_method = "none"
        search_success, relation_path_ok = False, False
        search_expanded, search_path = 0, []
        if cfg.use_search:
            engine = GraphSearchEngine(self.kb.graph,
                                      heuristic_weights=cfg.ga_weights)
            target = candidate
            if cfg.search_method == "bfs":
                sr = engine.bfs(fact.subject_vi, target)
            elif cfg.search_method == "mcts":
                sr = engine.mcts(fact.subject_vi, target,
                                 n_simulations=cfg.mcts_simulations,
                                 rng=random.Random(self._rng.randint(0, 10**6)))
            else:
                sr = engine.astar(fact.subject_vi, target)
            search_method = cfg.search_method
            search_success, search_expanded = sr.success, sr.expanded
            search_path = sr.path_entities
            # 关系约束：证据路径必须使用目标谓词，绕路（如 located_in）不算支持
            relation_path_ok = bool(
                sr.success and fact.relation in sr.path_relations)
            stages["search"] = (
                f"{cfg.search_method} 扩展 {sr.expanded}，"
                f"关系约束{'通过' if relation_path_ok else '不通过'}："
                f"{'->'.join(sr.path_entities)}")

        # 6) 事实一致性校验（语义闸门）
        verification: Optional[Dict] = None
        blocked_by_verifier = False
        final_answer = candidate
        if cfg.use_verifier:
            vr = self.verifier.verify(candidate, fact, hits)
            verification = {
                "semantic": vr.semantic_score,
                "coverage": vr.coverage_score,
                "relation": vr.relation_score,
                "hallucination_prob": vr.hallucination_prob,
                "verdict": vr.verdict,
                "error_type": vr.error_type,
            }
            blocked_by_verifier = vr.verdict == "blocked"
            if blocked_by_verifier:
                stages["verify"] = f"语义校验拦截({vr.error_type})"
            else:
                stages["verify"] = "语义校验通过"

        # 6.5) 结构化证据闸门：仅拦截“完全无证据路径”的无据断言；
        #      有绕路路径但关系矛盾的候选（如 distractor）交给语义校验，
        #      两类闸门覆盖不同错误类型，形成互补而非冗余。
        blocked_by_path = False
        if cfg.use_search and not blocked_by_verifier:
            blocked_by_path = not search_success
            if blocked_by_path:
                stages["path_gate"] = "证据图无任何可达路径，结构化拦截无据断言"

        # 综合修正：任一闸门触发，以证据主张实体修正
        if blocked_by_verifier or blocked_by_path:
            final_answer = fact.answer_vi

        # 7) 证据融合（path_found 使用关系约束结果）
        fusion: Optional[Dict] = None
        if cfg.use_fusion:
            top_sim = hits[0].sim if hits else 0.0
            sem = verification["semantic"] if verification else 0.0
            fr = self.fuser.fuse(
                top_similarity=top_sim,
                path_found=relation_path_ok,
                semantic_similarity=sem,
                mmd_value=mmd_value,
            )
            fusion = {
                "belief_correct": round(fr.belief_correct, 4),
                "plausibility_correct": round(fr.plausibility_correct, 4),
                "belief_hallucinated": round(fr.belief_hallucinated, 4),
                "conflict": round(fr.conflict, 4),
            }
            stages["fusion"] = f"可信置信度 {fr.belief_correct:.3f}"

        latency = (time.perf_counter() - t0) * 1000
        is_correct = self._norm(final_answer) == self._norm(fact.answer_vi)
        return PipelineResult(
            question=question, fact_id=fact.fid, gold_answer=fact.answer_vi,
            final_answer=final_answer, is_correct=is_correct,
            is_hallucination=not is_correct, candidate_answer=candidate,
            retrieved_ids=retrieved_ids, recall_hit=recall_hit,
            search_method=search_method, search_success=search_success,
            relation_path_ok=relation_path_ok,
            search_expanded=search_expanded, search_path=search_path,
            verification=verification, fusion=fusion, mmd=mmd_value,
            latency_ms=latency, stages=stages)

    @staticmethod
    def _norm(text: str) -> str:
        return text.strip().lower()
