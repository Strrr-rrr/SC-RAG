# -*- coding: utf-8 -*-
"""特征分布校准模块（小样本特征校准在 RAG 语义空间的迁移）。

直接对应课堂报告 4（面向小样本图像分类的特征分布校准与原型自适应更新）：
- 特征均值方差校准单元：以“支持集（证据文档特征）”的通道统计量 μ、σ 对
  “查询集（问题/候选特征）”做标准化与仿射变换，缩小二者分布漂移；
- 原型自适应更新：以置信度加权、按动量修正各主题证据原型；
- 最大均值差异（MMD）：度量问题与证据特征分布距离，作为重排与校验信号。

图像任务中的“支持集/查询集”在此分别对应“检索证据特征/问题与候选特征”，
从而把针对特征分布漂移的校准思想迁移到低资源检索增强推理场景。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# RBF 核最大均值差异（MMD），对应报告 4 的分布对齐正则项
# ---------------------------------------------------------------------------
def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    sq_x = np.sum(X ** 2, axis=1)[:, None]
    sq_y = np.sum(Y ** 2, axis=1)[None, :]
    dist2 = np.maximum(sq_x + sq_y - 2.0 * (X @ Y.T), 0.0)
    if gamma is None:
        gamma = 1.0 / max(X.shape[1], 1)
    return np.exp(-gamma * dist2)


def mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> float:
    """两批特征分布的无偏 MMD^2，越小越一致。"""
    Kxx = rbf_kernel(X, X, gamma)
    Kyy = rbf_kernel(Y, Y, gamma)
    Kxy = rbf_kernel(X, Y, gamma)
    nx, ny = len(X), len(Y)
    # 去掉对角项以降低偏差
    val_xx = (Kxx.sum() - np.trace(Kxx)) / max(nx * (nx - 1), 1)
    val_yy = (Kyy.sum() - np.trace(Kyy)) / max(ny * (ny - 1), 1)
    val_xy = Kxy.sum() / max(nx * ny, 1)
    return float(max(val_xx + val_yy - 2.0 * val_xy, 0.0))


# ---------------------------------------------------------------------------
# 特征均值方差校准单元
# ---------------------------------------------------------------------------
class FeatureCalibrator:
    """以证据（支持集）统计量校准查询/候选（查询集）特征。

    标准化: z = (x - μ) / (σ + ε)
    仿射  : x' = γ · z + β
    校准后重新 L2 归一化，保持共享语义空间的度量性质。
    """

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = eps
        self.mu: Optional[np.ndarray] = None
        self.sigma: Optional[np.ndarray] = None
        self.gamma: Optional[np.ndarray] = None
        self.beta: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, support_features: np.ndarray) -> "FeatureCalibrator":
        X = np.atleast_2d(np.asarray(support_features, dtype=float))
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0)
        d = X.shape[1]
        # 仿射参数初始化为恒等变换，可经 fit_affine_step 进一步优化
        self.gamma = np.ones(d)
        self.beta = np.zeros(d)
        self._fitted = True
        return self

    def calibrate(self, query_features: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("calibrator must be fitted before calibrate()")
        X = np.atleast_2d(np.asarray(query_features, dtype=float))
        z = (X - self.mu) / (self.sigma + self.eps)
        out = self.gamma * z + self.beta
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    def fit_affine_step(self, support_features: np.ndarray,
                        query_features: np.ndarray, lr: float = 0.05) -> float:
        """以 MMD 对 γ、β 做一步梯度下降（对应报告 4 中可学习仿射参数的训练）。

        返回本步校准后的 MMD，用于观察分布对齐收敛情况。
        """
        S = np.atleast_2d(np.asarray(support_features, dtype=float))
        Q = np.atleast_2d(np.asarray(query_features, dtype=float))
        # 数值梯度（参数维度可控，离线演示足够稳健）
        before = mmd_rbf(S, self.calibrate(Q))
        grad_g = np.zeros_like(self.gamma)
        grad_b = np.zeros_like(self.beta)
        h = 1e-3
        for i in range(len(self.gamma)):
            self.gamma[i] += h
            up = mmd_rbf(S, self.calibrate(Q))
            self.gamma[i] -= h
            grad_g[i] = (up - before) / max(h, 1e-8)

            self.beta[i] += h
            up = mmd_rbf(S, self.calibrate(Q))
            self.beta[i] -= h
            grad_b[i] = (up - before) / max(h, 1e-8)

        self.gamma -= lr * grad_g
        self.beta -= lr * grad_b
        after = mmd_rbf(S, self.calibrate(Q))
        return after


# ---------------------------------------------------------------------------
# 原型自适应更新（置信度加权 + 动量更新）
# ---------------------------------------------------------------------------
class EvidencePrototypeStore:
    """各主题证据原型的初始化、置信度加权并入与动量更新。"""

    def __init__(self, momentum: float = 0.9) -> None:
        self.momentum = momentum
        self._prototypes: Dict[str, np.ndarray] = {}

    def initialize(self, topic: str, seed_features: np.ndarray) -> np.ndarray:
        proto = np.atleast_2d(seed_features).mean(axis=0)
        self._prototypes[topic] = self._renorm(proto)
        return self._prototypes[topic]

    def update(self, topic: str, sample_feature: np.ndarray,
               confidence: float) -> np.ndarray:
        """p <- m · p + (1 - m) · p_tilde，p_tilde 并入置信度加权样本。"""
        if topic not in self._prototypes:
            return self.initialize(topic, np.atleast_2d(sample_feature))
        p = self._prototypes[topic]
        p_tilde = self._renorm(p + confidence * np.asarray(sample_feature))
        new_p = self.momentum * p + (1.0 - self.momentum) * p_tilde
        self._prototypes[topic] = self._renorm(new_p)
        return self._prototypes[topic]

    def get(self, topic: str) -> Optional[np.ndarray]:
        return self._prototypes.get(topic)

    @staticmethod
    def _renorm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
