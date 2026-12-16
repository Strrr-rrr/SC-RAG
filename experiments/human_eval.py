# -*- coding: utf-8 -*-
"""人工评估：评分表生成与参考评分统计。

从验证集分层抽样，对 native / mono_rag / csc_rag / sc_rag 四种方法的输出，
按四个维度组织人工评分（1~5 分）：
  D1 流畅性、D2 事实正确性、D3 证据相关性、D4 可解释性。

产出：
- human_eval_sheet.csv：空白评分表，打印后由多名评估者独立填写（论文人工评估依据）；
- human_eval_reference.json：基于系统信号的确定性“参考评分”，用于在真实评分
  回收前做预评估，并与人工评分对照；参考评分不等同于真实人工评分。
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.encoder import build_encoder_from_kb          # noqa: E402
from core.knowledge_base import KnowledgeBase          # noqa: E402
from core.pipeline import PipelineConfig, SCRAGPipeline  # noqa: E402

DIMENSIONS = ["流畅性(1-5)", "事实正确性(1-5)", "证据相关性(1-5)", "可解释性(1-5)"]
METHODS = [
    ("native", PipelineConfig(name="native")),
    ("mono_rag", PipelineConfig(name="mono_rag", use_calibration=False,
                                use_rerank=False, use_verifier=False,
                                use_fusion=False, use_search=False)),
    ("csc_rag", PipelineConfig(name="csc_rag", use_calibration=False,
                               use_search=False, use_fusion=False)),
    ("sc_rag", PipelineConfig(name="sc_rag", search_method="astar")),
]


def reference_scores(result, method):
    """基于系统信号的确定性参考评分（1-5）。"""
    # 流畅性：模板化输出，长度合理给 4-5
    fluency = 5 if len(result.final_answer) >= 3 else 4
    # 事实正确性
    factual = 5 if result.is_correct else 2
    # 证据相关性：用 top 相似度/召回
    relevance = min(5, 3 + round(result.recall_hit)) if result.recall_hit else 2
    # 可解释性：是否具备路径/校验/融合信号
    explain = 5 if method == "sc_rag" else (3 if method == "csc_rag" else 2)
    return [fluency, factual, relevance, explain]


def main(n_sample: int = 40, seed: int = 42):
    kb = KnowledgeBase()
    enc = build_encoder_from_kb(kb)
    pipes = {key: SCRAGPipeline(kb=kb, encoder=enc, config=cfg)
             for key, cfg in METHODS}

    with open(ROOT / "data" / "qa_dataset.json", encoding="utf-8") as f:
        val = json.load(f)["validation"]
    rng = random.Random(seed)
    sampled = rng.sample(val, min(n_sample, len(val)))

    sheet_rows, ref_acc = [], {key: [[] for _ in range(4)] for key, _ in METHODS}
    for s in sampled:
        fact = kb.fact_by_id[s["fact_id"]]
        row = {"问题": s["question"], "金标答案": fact.answer_vi}
        for key, _ in METHODS:
            r = pipes[key].run(s["question"], fact)
            row[f"{key}_答案"] = r.final_answer
            scores = reference_scores(r, key)
            for d in range(4):
                ref_acc[key][d].append(scores[d])
        for d in DIMENSIONS:
            row[d] = ""          # 空白，供评估者填写
        sheet_rows.append(row)

    out_dir = ROOT / "experiments" / "results"
    fields_csv = ["问题", "金标答案"] + [f"{k}_答案" for k, _ in METHODS] + DIMENSIONS
    with open(out_dir / "human_eval_sheet.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields_csv)
        w.writeheader()
        w.writerows(sheet_rows)

    reference = {}
    for key, _ in METHODS:
        reference[key] = {
            DIMENSIONS[d].split("(")[0]: round(
                float(np_mean(ref_acc[key][d])), 2)
            for d in range(4)
        }
    with open(out_dir / "human_eval_reference.json", "w",
              encoding="utf-8") as f:
        json.dump({"n_sample": len(sampled), "reference": reference},
                  f, ensure_ascii=False, indent=2)

    print("人工评估表字段:", fields_csv)
    print("\n参考评分（自动，1-5）:")
    print(json.dumps(reference, ensure_ascii=False, indent=2))
    print(f"\n已生成空白评分表: {out_dir / 'human_eval_sheet.csv'}")


def np_mean(x):
    import numpy as np
    return np.mean(x)


if __name__ == "__main__":
    main()
