# -*- coding: utf-8 -*-
"""分层纵深防御评估与置信度校准。

在验证集上构造“无防护候选”（纯相似度检索 + 抽取式生成），对其中的事实错误，
让重排、路径搜索、语义校验、证据融合四个模块分别独立判定，量化：
- 各模块独立检测率 / 漏检率；
- 模块间检测重叠与组合（完整漏斗）检测率；
- 置信度校准误差 ECE（Expected Calibration Error）。

这是系统论文中典型的 defense-in-depth 量化分析，所有数字均由代码真实产生。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.encoder import build_encoder_from_kb          # noqa: E402
from core.knowledge_base import KnowledgeBase          # noqa: E402
from core.generator import AnswerGenerator             # noqa: E402
from core.pipeline import PipelineConfig, SCRAGPipeline  # noqa: E402
from core.search import GraphSearchEngine              # noqa: E402


def main():
    kb = KnowledgeBase()
    enc = build_encoder_from_kb(kb)
    pipe = SCRAGPipeline(kb=kb, encoder=enc,
                         config=PipelineConfig(name="SC-RAG", search_method="astar"))
    gen = AnswerGenerator()
    with open(ROOT / "data" / "qa_dataset.json", encoding="utf-8") as f:
        val = json.load(f)["validation"]

    error_cases = []
    all_conf, all_correct = [], []
    for s in val:
        fact = kb.fact_by_id[s["fact_id"]]
        q = enc.encode_one(s["question"])
        raw = pipe.retriever.retrieve_raw(q)
        candidate = gen.evidence_generate(fact, raw)
        is_error = candidate.strip().lower() != fact.answer_vi.strip().lower()

        # 完整流水线（用于置信度校准）
        full_r = pipe.run(s["question"], fact)
        conf = full_r.fusion["plausibility_correct"] if full_r.fusion else 0.5
        all_conf.append(conf)
        all_correct.append(1.0 if full_r.is_correct else 0.0)

        if is_error:
            # 各模块独立检测
            reranked = pipe.retriever.retrieve_reranked(q)
            det_rerank = reranked[0].claim.strip().lower() == fact.answer_vi.strip().lower()

            engine = GraphSearchEngine(kb.graph)
            sr = engine.astar(fact.subject_vi, candidate)
            relation_ok = sr.success and fact.relation in sr.path_relations
            det_path = (not sr.success) or (not relation_ok)

            vr = pipe.verifier.verify(candidate, fact, raw)
            det_verifier = vr.verdict == "blocked"

            fused = pipe.fuser.fuse(
                top_similarity=raw[0].sim, path_found=relation_ok,
                semantic_similarity=vr.semantic_score,
                mmd_value=pipe.run(s["question"], fact).mmd or 0.0)
            det_fusion = fused.belief_hallucinated >= 0.5

            error_cases.append({
                "qid": s["qid"], "candidate": candidate,
                "gold": fact.answer_vi,
                "det": {
                    "rerank": det_rerank, "path": det_path,
                    "verifier": det_verifier, "fusion": det_fusion,
                },
            })

    n_err = len(error_cases)
    layers = ["rerank", "path", "verifier", "fusion"]
    layer_stats = {}
    for layer in layers:
        hits = sum(c["det"][layer] for c in error_cases)
        layer_stats[layer] = {
            "detected": hits,
            "detection_rate": round(hits / max(n_err, 1) * 100, 2),
            "miss_rate": round((n_err - hits) / max(n_err, 1) * 100, 2),
        }

    # 组合检测：任一模块检测即拦截
    combo = sum(any(c["det"][l] for l in layers) for c in error_cases)
    # 两两重叠
    overlap = {}
    for i, a in enumerate(layers):
        for b in layers[i + 1:]:
            both = sum(c["det"][a] and c["det"][b] for c in error_cases)
            overlap[f"{a}+{b}"] = both

    # ECE：置信度分桶
    bins = np.linspace(0, 1, 11)
    conf_arr, correct_arr = np.array(all_conf), np.array(all_correct)
    ece = 0.0
    bin_detail = []
    for i in range(10):
        mask = (conf_arr >= bins[i]) & (conf_arr < bins[i + 1])
        if mask.sum() > 0:
            acc_b = correct_arr[mask].mean()
            conf_b = conf_arr[mask].mean()
            ece += mask.mean() * abs(acc_b - conf_b)
            bin_detail.append({"range": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                               "count": int(mask.sum()),
                               "accuracy": round(acc_b, 3),
                               "confidence": round(conf_b, 3)})

    out = {
        "total_validation": len(val),
        "error_cases": n_err,
        "baseline_error_rate": round(n_err / len(val) * 100, 2),
        "layer_detection": layer_stats,
        "combined_detected": combo,
        "combined_detection_rate": round(combo / max(n_err, 1) * 100, 2),
        "pairwise_overlap": overlap,
        "ece": round(float(ece), 4),
        "bin_detail": bin_detail,
    }
    out_path = ROOT / "experiments" / "results" / "defense_in_depth.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已保存: {out_path}")


if __name__ == "__main__":
    main()
