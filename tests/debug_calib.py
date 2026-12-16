# -*- coding: utf-8 -*-
"""调试校准导致的失败案例。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from core.encoder import build_encoder_from_kb
from core.knowledge_base import KnowledgeBase
from core.pipeline import PipelineConfig, SCRAGPipeline

kb = KnowledgeBase()
enc = build_encoder_from_kb(kb)
with open(ROOT / "data" / "qa_dataset.json", encoding="utf-8") as f:
    ds = json.load(f)

full = SCRAGPipeline(kb=kb, encoder=enc,
                     config=PipelineConfig(name="SC-RAG", search_method="astar"))
no_calib = SCRAGPipeline(kb=kb, encoder=enc,
                         config=PipelineConfig(name="SC-RAG", search_method="astar",
                                              use_calibration=False))
count = 0
for s in ds["validation"]:
    fact = kb.fact_by_id[s["fact_id"]]
    r1 = full.run(s["question"], fact)
    r0 = no_calib.run(s["question"], fact)
    if (not r1.is_correct) and r0.is_correct:
        count += 1
        print(f"\n问题: {s['question']}  金标: {fact.answer_vi}")
        print(f"完整系统候选: {r1.candidate_answer} -> 最终 {r1.final_answer}")
        print(f"无校准候选: {r0.candidate_answer} -> 最终 {r0.final_answer}")
        if r1.verification:
            print(f"完整校验: {r1.verification}")
        if r0.verification:
            print(f"无校准校验: {r0.verification}")
        if count >= 5:
            break
print(f"\n共找到 {count} 个校准致错案例（前5个）")
