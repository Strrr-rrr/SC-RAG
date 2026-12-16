# -*- coding: utf-8 -*-
"""根据实验结果生成论文配图（中文）。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

with open(RES / "summary.json", encoding="utf-8") as f:
    summary = json.load(f)
with open(RES / "defense_in_depth.json", encoding="utf-8") as f:
    defense = json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# 图1：主结果（幻觉率 vs 准确率）
keys = ["native", "mono_rag", "csc_rag", "sc_astar_ga"]
labels = ["原生大模型", "单语RAG", "CSC-RAG", "SC-RAG/A*-GA"]
hall = [summary["configs"][k]["hallucination_rate"] for k in keys]
acc = [summary["configs"][k]["answer_accuracy"] for k in keys]
x = np.arange(len(keys))
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - 0.2, hall, 0.4, label="幻觉率/%", color="#dc2626", alpha=0.85)
b2 = ax.bar(x + 0.2, acc, 0.4, label="准确率/%", color="#16a34a", alpha=0.85)
ax.bar_label(b1, fmt="%.1f", fontsize=9)
ax.bar_label(b2, fmt="%.1f", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 110); ax.set_ylabel("百分比/%"); ax.legend()
ax.set_title("图1  不同方法在越南语事实问答上的幻觉率与准确率")
save(fig, "fig1_main.png")

# 图2：搜索方法扩展节点
skeys = ["sc_bfs", "sc_astar", "sc_astar_ga", "sc_mcts"]
slabels = ["BFS", "A*手工", "A*-GA", "MCTS"]
expanded = [summary["configs"][k]["avg_expanded"] for k in skeys]
fig, ax = plt.subplots(figsize=(7.5, 4))
bars = ax.bar(slabels, expanded, color=["#2563eb", "#0ea5e9", "#6366f1", "#f59e0b"], alpha=0.88)
ax.bar_label(bars, fmt="%.2f", fontsize=9)
ax.set_ylabel("平均扩展节点数"); ax.set_title("图2  各路径搜索方法的推理代价（扩展节点越少越高效）")
save(fig, "fig2_search.png")

# 图3：消融
akeys = ["full", "no_calib", "no_rerank", "no_search", "no_verifier", "no_fusion"]
alabels = ["完整", "去校准", "去重排", "去路径", "去校验", "去融合"]
a_hall = [summary["ablations"][k]["hallucination_rate"] for k in akeys]
a_acc = [summary["ablations"][k]["answer_accuracy"] for k in akeys]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(alabels, a_hall, "o-", label="幻觉率/%", color="#dc2626")
ax.plot(alabels, a_acc, "s-", label="准确率/%", color="#16a34a")
for i, v in enumerate(a_hall):
    ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 6), fontsize=8)
ax.set_ylim(60, 105); ax.set_ylabel("百分比/%"); ax.legend()
ax.set_title("图3  核心模块消融实验")
save(fig, "fig3_ablation.png")

# 图4：分层检测率
layers = ["rerank", "path", "verifier", "fusion"]
llabels = ["对比重排", "路径搜索", "事实校验", "证据融合"]
det = [defense["layer_detection"][l]["detection_rate"] for l in layers]
fig, ax = plt.subplots(figsize=(7.5, 4))
bars = ax.bar(llabels, det, color=["#6366f1", "#2563eb", "#0ea5e9", "#94a3b8"], alpha=0.9)
ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
ax.set_ylim(0, 110); ax.set_ylabel("独立检测率/%")
ax.set_title(f"图4  各模块对 {defense['error_cases']} 个无防护错误的独立检测率")
save(fig, "fig4_defense.png")

# 图5：置信度校准
bins = defense["bin_detail"]
br = [b["range"] for b in bins]
ba = [b["accuracy"] for b in bins]
bc = [b["confidence"] for b in bins]
xx = np.arange(len(bins))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(xx - 0.2, ba, 0.4, label="实际正确率", color="#16a34a", alpha=0.85)
ax.bar(xx + 0.2, bc, 0.4, label="平均置信度", color="#2563eb", alpha=0.85)
ax.set_xticks(xx); ax.set_xticklabels(br, rotation=20)
ax.set_ylim(0, 1.1); ax.legend(); ax.set_ylabel("比例")
ax.set_title(f"图5  置信度校准（ECE = {defense['ece']}）")
save(fig, "fig5_calibration.png")

# 图6：系统架构流程
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(0, 10); ax.set_ylim(0, 16); ax.axis("off")
steps = [
    "越南语问题",
    "双语对比语义编码\n(TF-IDF+SVD+L2)",
    "特征校准 + 精准原型锚定",
    "检索与对比式重排\n(图谱一致性+困难负样本)",
    "路径搜索 BFS/A*/MCTS\n(遗传算法优化权重)",
    "答案生成",
    "事实一致性校验\n(语义/覆盖/关系)",
    "D-S 证据融合\n(Dempster/Murphy)",
    "可信答案 + 置信度 + 证据链",
]
colors = ["#0f172a", "#1d4ed8", "#4338ca", "#6d28d9", "#7c3aed",
          "#0891b2", "#0e7490", "#15803d", "#166534"]
box_h, gap = 1.15, 0.55
y = 15
centers = []
for i, (s, c) in enumerate(zip(steps, colors)):
    box = FancyBboxPatch((1.5, y - box_h), 7, box_h,
                         boxstyle="round,pad=0.08,rounding_size=0.15",
                         linewidth=0, facecolor=c, alpha=0.92)
    ax.add_patch(box)
    ax.text(5, y - box_h / 2, s, ha="center", va="center",
            color="white", fontsize=10.5, fontweight="bold")
    centers.append(y - box_h)
    y -= box_h + gap
for i in range(len(steps) - 1):
    y_from = centers[i]
    y_to = centers[i + 1] + box_h
    arr = FancyArrowPatch((5, y_from), (5, y_to),
                          arrowstyle="-|>", mutation_scale=16,
                          color="#475569", linewidth=1.6)
    ax.add_patch(arr)
ax.set_title("图6  SC-RAG 系统总体架构", fontsize=13)
save(fig, "fig6_architecture.png")

print("\n全部配图生成完成:", FIG)
