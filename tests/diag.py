# -*- coding: utf-8 -*-
"""诊断：raw vs reranked 检索 top1 正确性，以及 mono 流水线错误率。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.encoder import build_encoder_from_kb
from core.knowledge_base import KnowledgeBase
from core.pipeline import PipelineConfig, SCRAGPipeline
from core.retriever import ContrastiveRetriever

kb = KnowledgeBase()
print(f"文档: 有效 {kb.valid_doc_count()}, 误导 {kb.misinformation_doc_count()}, "
      f"噪声 {kb.noise_doc_count()}")
enc = build_encoder_from_kb(kb)
retriever = ContrastiveRetriever(kb, enc)

with open(ROOT / "data" / "qa_dataset.json", encoding="utf-8") as f:
    ds = json.load(f)
val = ds["validation"][:60]
n = len(val)

raw_wrong, rerank_wrong = 0, 0
for s in val:
    fact = kb.fact_by_id[s["fact_id"]]
    q = enc.encode_one(s["question"])
    if retriever.retrieve_raw(q)[0].claim.strip().lower() != fact.answer_vi.strip().lower():
        raw_wrong += 1
    if retriever.retrieve_reranked(q)[0].claim.strip().lower() != fact.answer_vi.strip().lower():
        rerank_wrong += 1
print(f"raw 检索 top1 错误率: {raw_wrong/n*100:.1f}%")
print(f"reranked top1 错误率: {rerank_wrong/n*100:.1f}%")

mono = SCRAGPipeline(kb=kb, encoder=enc,
                     config=PipelineConfig(name="mono", use_calibration=False,
                                           use_rerank=False, use_verifier=False,
                                           use_fusion=False, search_method="bfs"))
mono_err = sum(not mono.run(s["question"], kb.fact_by_id[s["fact_id"]]).is_correct
                for s in val)
print(f"mono_rag 最终错误率: {mono_err/n*100:.1f}%")
