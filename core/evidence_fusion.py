# -*- coding: utf-8 -*-
"""D-S 证据融合模块。

对应课堂报告 2（智能家居安全异常检测）中的 Dempster-Shafer 证据理论，
在 SC-RAG 中把检索、路径搜索、语义比对、分布校准等多源信号作为独立证据，
通过 Dempster 正交和融合为答案“可信/幻觉”的统一置信度，并以 Murphy
加权平均修正高冲突证据，缓解 Zadeh 悖论。

辨识框架 Θ = {C(correct 可信), H(hallucinated 幻觉)}，
幂集假设键为 "C"、"H"、"U"(=Θ，不确定)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


BPA = Dict[str, float]


def normalize_bpa(mass: BPA) -> BPA:
    total = sum(mass.values())
    if total <= 0:
        return {"C": 0.0, "H": 0.0, "U": 1.0}
    return {k: mass.get(k, 0.0) / total for k in ("C", "H", "U")}


def dempster_combine(m1: BPA, m2: BPA) -> BPA:
    """两条 mass 的 Dempster 正交和（同时返回冲突系数 K）。"""
    keys = ("C", "H", "U")
    conflict = 0.0
    combined: BPA = {k: 0.0 for k in keys}
    for a in keys:
        for b in keys:
            val = m1[a] * m2[b]
            if a != "U" and b != "U" and a != b:
                conflict += val          # C 与 H 直接冲突
            else:
                if a == "U":
                    combined[b] += val
                elif b == "U":
                    combined[a] += val
                else:
                    combined[a] += val   # 同键（含 U-U）
    if conflict >= 0.999999:
        return {"C": 0.0, "H": 0.0, "U": 1.0}
    scale = 1.0 - conflict
    return normalize_bpa({k: v / scale for k, v in combined.items()})


def combine_all(masses: Sequence[BPA]) -> BPA:
    if not masses:
        return {"C": 0.0, "H": 0.0, "U": 1.0}
    acc = normalize_bpa(masses[0])
    for m in masses[1:]:
        acc = dempster_combine(acc, normalize_bpa(m))
    return acc


def conflict_coefficient(masses: Sequence[BPA]) -> float:
    """计算多源证据两两组合的平均冲突系数 K（取值 0~1）。"""
    if len(masses) < 2:
        return 0.0
    keys = ("C", "H")
    pairs, k_total = 0, 0.0
    for i in range(len(masses)):
        for j in range(i + 1, len(masses)):
            pairs += 1
            pair_k = 0.0
            for a in keys:
                for b in keys:
                    if a != b:
                        pair_k += masses[i][a] * masses[j][b]
            k_total += pair_k
    return min(k_total / max(pairs, 1), 1.0)


def murphy_average_combine(masses: Sequence[BPA]) -> BPA:
    """Murphy 式修正：先对各源 mass 算术平均，再自组合 n-1 次。

    高冲突下可抑制离群证据的过度影响（报告 2 的冲突优化）。
    """
    n = len(masses)
    if n == 0:
        return {"C": 0.0, "H": 0.0, "U": 1.0}
    avg: BPA = {k: sum(m.get(k, 0.0) for m in masses) / n
                for k in ("C", "H", "U")}
    acc = normalize_bpa(avg)
    for _ in range(n - 1):
        acc = dempster_combine(acc, normalize_bpa(avg))
    return acc


# ---------------------------------------------------------------------------
# 从系统信号构造各证据源的 BPA
# ---------------------------------------------------------------------------
def retrieval_mass(top_similarity: float) -> BPA:
    s = max(0.0, min(1.0, top_similarity))
    return normalize_bpa({"C": 0.8 * s, "H": 0.8 * (1.0 - s), "U": 0.2})


def path_mass(path_found: bool) -> BPA:
    if path_found:
        return {"C": 0.75, "H": 0.05, "U": 0.2}
    return {"C": 0.05, "H": 0.75, "U": 0.2}


def semantic_mass(semantic_similarity: float) -> BPA:
    s = max(0.0, min(1.0, semantic_similarity))
    return normalize_bpa({"C": 0.7 * s, "H": 0.7 * (1.0 - s), "U": 0.3})


def calibration_mass(mmd_value: float) -> BPA:
    # MMD 越小分布越一致 -> 越可信
    support = max(0.0, 1.0 - min(mmd_value, 1.0))
    return normalize_bpa({"C": 0.6 * support, "H": 0.6 * (1.0 - support), "U": 0.4})


@dataclass
class FusionResult:
    belief_correct: float          # Bel(C)
    plausibility_correct: float   # Pl(C) = Bel(C) + m(U)
    belief_hallucinated: float
    conflict: float
    raw_mass: BPA


class EvidenceFuser:
    """封装多源 BPA 构造与 Dempster/Murphy 融合。"""

    def fuse(self, top_similarity: float, path_found: bool,
             semantic_similarity: float, mmd_value: float,
             use_murphy: bool = True) -> FusionResult:
        masses = [
            retrieval_mass(top_similarity),
            path_mass(path_found),
            semantic_mass(semantic_similarity),
            calibration_mass(mmd_value),
        ]
        k = conflict_coefficient(masses)
        mass = murphy_average_combine(masses) if use_murphy else combine_all(masses)
        return FusionResult(
            belief_correct=mass["C"],
            plausibility_correct=mass["C"] + mass["U"],
            belief_hallucinated=mass["H"],
            conflict=k,
            raw_mass=mass,
        )
