# -*- coding: utf-8 -*-
"""SC-RAG 对比实验与消融实验脚本。

在 340 条越南语事实问答验证集上运行全部系统配置，统计幻觉率、回答准确率、
Recall@5、平均扩展节点数、平均延迟等指标，并以遗传算法优化 A* 启发权重。
所有结果写入 experiments/results/，论文中的数据均由本脚本真实产生、可复现。
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.encoder import build_encoder_from_kb          # noqa: E402
from core.knowledge_base import KnowledgeBase          # noqa: E402
from core.pipeline import PipelineConfig, SCRAGPipeline  # noqa: E402
from core.search import GeneticWeightOptimizer         # noqa: E402


def load_dataset():
    with open(ROOT / "data" / "qa_dataset.json", "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(pipe, samples, kb):
    results = []
    for s in samples:
        fact = kb.fact_by_id[s["fact_id"]]
        r = pipe.run(s["question"], fact)
        results.append(r)
    n = len(results)
    halluc = sum(1 for r in results if r.is_hallucination) / n
    acc = sum(1 for r in results if r.is_correct) / n
    recall = sum(1 for r in results if r.recall_hit) / n
    expanded = np.mean([r.search_expanded for r in results])
    latency = np.mean([r.latency_ms for r in results])
    search_success = np.mean([r.search_success for r in results])
    return {
        "hallucination_rate": round(halluc * 100, 2),
        "answer_accuracy": round(acc * 100, 2),
        "recall_at5": round(recall * 100, 2),
        "avg_expanded": round(float(expanded), 3),
        "avg_latency_ms": round(float(latency), 4),
        "search_success": round(float(search_success) * 100, 2),
        "n": n,
    }, results


def main():
    t_start = time.time()
    kb = KnowledgeBase()
    print("拟合双语编码器...")
    encoder = build_encoder_from_kb(kb)
    dataset = load_dataset()
    val = dataset["validation"]
    train = dataset["train"]
    print(f"验证集 {len(val)} 条, 训练集 {len(train)} 条")

    # --- 遗传算法优化 A* 启发权重（在训练集对应的图任务上）---
    ga_tasks = list({(kb.fact_by_id[s["fact_id"]].subject_vi,
                      kb.fact_by_id[s["fact_id"]].answer_vi)
                     for s in train})
    print(f"运行遗传算法优化（{len(ga_tasks)} 个图任务）...")
    ga = GeneticWeightOptimizer(kb.graph, ga_tasks, pop_size=20, n_gen=20)
    ga_weights, ga_fit = ga.optimize()
    ga_weights = [round(float(x), 4) for x in ga_weights]
    print(f"GA 优化权重: {ga_weights}, 适应度 {ga_fit:.4f}")

    # --- 系统配置 ---
    configs = [
        ("native", "原生大模型(无检索)",
         PipelineConfig(name="native")),
        ("mono_rag", "普通单语RAG",
         PipelineConfig(name="mono_rag", use_calibration=False, use_rerank=False,
                        use_verifier=False, use_fusion=False, use_search=False)),
        ("csc_rag", "CSC-RAG(无搜索/校准)",
         PipelineConfig(name="csc_rag", use_calibration=False, use_search=False,
                        use_fusion=False, search_method="bfs")),
        ("sc_bfs", "SC-RAG/BFS",
         PipelineConfig(name="SC-RAG", search_method="bfs")),
        ("sc_astar", "SC-RAG/A*(手工权重)",
         PipelineConfig(name="SC-RAG", search_method="astar")),
        ("sc_astar_ga", "SC-RAG/A*-GA",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights)),
        ("sc_mcts", "SC-RAG/MCTS",
         PipelineConfig(name="SC-RAG", search_method="mcts", mcts_simulations=120)),
    ]

    summary = {"ga_weights": ga_weights, "ga_fitness": ga_fit,
               "ga_history": [round(x, 4) for x in ga.history], "configs": {}}
    all_raw = {}
    for key, label, cfg in configs:
        print(f"\n评估: {label} ...")
        pipe = SCRAGPipeline(kb=kb, config=cfg, encoder=encoder)
        metrics, raw = evaluate(pipe, val, kb)
        summary["configs"][key] = {"label": label, **metrics}
        all_raw[key] = raw
        print(f"  幻觉率 {metrics['hallucination_rate']}% | "
              f"准确率 {metrics['answer_accuracy']}% | "
              f"Recall@5 {metrics['recall_at5']}% | 扩展 {metrics['avg_expanded']}")

    # --- 消融实验（基于 A*-GA 完整系统逐项移除）---
    ablations = [
        ("full", "完整 SC-RAG", PipelineConfig(name="SC-RAG", search_method="astar",
                                               ga_weights=ga_weights)),
        ("no_calib", "去除特征校准",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights,
                        use_calibration=False)),
        ("no_rerank", "去除对比重排",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights,
                        use_rerank=False)),
        ("no_search", "去除路径搜索",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights,
                        use_search=False)),
        ("no_verifier", "去除事实校验",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights,
                        use_verifier=False)),
        ("no_fusion", "去除证据融合",
         PipelineConfig(name="SC-RAG", search_method="astar", ga_weights=ga_weights,
                        use_fusion=False)),
    ]
    summary["ablations"] = {}
    for key, label, cfg in ablations:
        print(f"\n消融: {label} ...")
        pipe = SCRAGPipeline(kb=kb, config=cfg, encoder=encoder)
        metrics, _ = evaluate(pipe, val, kb)
        summary["ablations"][key] = {"label": label, **metrics}
        print(f"  幻觉率 {metrics['hallucination_rate']}% | 准确率 {metrics['answer_accuracy']}%")

    # --- 分事实类型分析（首都 vs 地理极值）---
    summary["per_relation"] = {}
    raw_ga = all_raw["sc_astar_ga"]
    groups = {"capital": [], "geo_extreme": []}
    for r in raw_ga:
        fact = kb.fact_by_id[r.fact_id]
        g = "capital" if fact.relation == "capital" else "geo_extreme"
        groups[g].append(r)
    for g, rs in groups.items():
        summary["per_relation"][g] = {
            "n": len(rs),
            "accuracy": round(100 * np.mean([r.is_correct for r in rs]), 2),
            "avg_expanded": round(float(np.mean([r.search_expanded for r in rs])), 3),
        }

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # CSV 主结果
    with open(out_dir / "main_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["配置", "幻觉率/%", "准确率/%", "Recall@5/%", "平均扩展节点", "平均延迟/ms"])
        for key, _label, _cfg in configs:
            m = summary["configs"][key]
            w.writerow([m["label"], m["hallucination_rate"], m["answer_accuracy"],
                        m["recall_at5"], m["avg_expanded"], m["avg_latency_ms"]])

    with open(out_dir / "ablation_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["消融配置", "幻觉率/%", "准确率/%", "Recall@5/%", "平均扩展节点"])
        for key, _label, _cfg in ablations:
            m = summary["ablations"][key]
            w.writerow([m["label"], m["hallucination_rate"], m["answer_accuracy"],
                        m["recall_at5"], m["avg_expanded"]])

    print(f"\n全部实验完成，耗时 {time.time() - t_start:.1f}s，结果已保存至 {out_dir}")


if __name__ == "__main__":
    main()
