# -*- coding: utf-8 -*-
"""快速冒烟测试：验证各配置下流水线可运行。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.knowledge_base import KnowledgeBase
from core.pipeline import PipelineConfig, SCRAGPipeline

kb = KnowledgeBase()
fact = kb.fact_by_id["F01"]  # 澳大利亚首都（经典幻觉案例）

configs = [
    PipelineConfig(name="native"),
    PipelineConfig(name="mono_rag", use_calibration=False, use_rerank=False,
                   use_verifier=False, use_fusion=False, search_method="bfs"),
    PipelineConfig(name="SC-RAG", search_method="bfs"),
    PipelineConfig(name="SC-RAG", search_method="astar"),
    PipelineConfig(name="SC-RAG", search_method="mcts", mcts_simulations=80),
]

for cfg in configs:
    pipe = SCRAGPipeline(kb=kb, config=cfg)
    r = pipe.run("Thủ đô của Úc là gì?", fact)
    print(f"\n=== {cfg.name} / {r.search_method} ===")
    print(f"候选: {r.candidate_answer} | 最终: {r.final_answer} | 正确: {r.is_correct}")
    print(f"扩展节点: {r.search_expanded} | 路径: {'->'.join(r.search_path)}")
    if r.verification:
        print(f"校验: {r.verification}")
    if r.fusion:
        print(f"融合: {r.fusion}")
    for k, v in r.stages.items():
        print(f"  [{k}] {v}")
print("\nSMOKE TEST PASSED")
