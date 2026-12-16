# -*- coding: utf-8 -*-
"""双语对比语义编码器。

对应课堂报告 5（CSC-RAG）的“双语对比语义编码器”模块，并借鉴课堂报告 3 中
“共享语义空间”的思想：把越南语问题与中、越双语文档统一映射到 L2 归一化的
稠密语义空间，使语义等价而字面不同的文本获得相近向量，向量内积即余弦相似度。

演示版以字符级 n-gram TF-IDF 叠加截断 SVD 近似对比编码器，完全离线、轻量可运行；
生产环境可将本模块平滑替换为 LaBSE / 多语言 MiniLM 等对比句向量模型，接口保持不变。
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer


class BilingualContrastiveEncoder:
    """字符 n-gram TF-IDF -> 截断 SVD -> L2 归一化的双语文本编码器。"""

    def __init__(self, n_components: int = 128, ngram_range=(2, 4),
                 random_state: int = 42) -> None:
        self.ngram_range = ngram_range
        self.n_components = n_components
        self.random_state = random_state
        # char_wb 仅在词边界内生成字符 n-gram，对带声调的越南语与表意中文均稳健，
        # 可缓解形态变化与分词差异导致的稀疏问题。
        self._tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=1,
            sublinear_tf=True,
            norm="l2",
        )
        self._fitted = False
        self._svd: TruncatedSVD | None = None
        self._output_dim: int = n_components

    # ------------------------------------------------------------------ fit
    def fit(self, texts: Sequence[str]) -> "BilingualContrastiveEncoder":
        sparse = self._tfidf.fit_transform(texts)
        # SVD 维度不能超过特征数与样本数
        k = min(self.n_components, max(1, sparse.shape[1] - 1),
                max(1, sparse.shape[0] - 1))
        self._output_dim = k
        self._svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        dense = self._svd.fit_transform(sparse)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._normalized = dense / norms
        self._fitted = True
        return self

    # --------------------------------------------------------------- encode
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("encoder must be fitted before encode()")
        sparse = self._tfidf.transform(texts)
        dense = self._svd.transform(sparse)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    # ------------------------------------------------------------ similarity
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """L2 归一化向量之间的余弦相似度（点积）。"""
        a = np.atleast_2d(a)
        b = np.atleast_2d(b)
        return a @ b.T

    @property
    def dim(self) -> int:
        return self._output_dim

    @property
    def is_fitted(self) -> bool:
        return self._fitted


def build_encoder_from_kb(kb, n_components: int = 128) -> BilingualContrastiveEncoder:
    """用知识库全部中、越双语文档拟合编码器。"""
    corpus: List[str] = []
    for d in kb.documents:
        corpus.append(d.text_vi)
        corpus.append(d.text_zh)
    enc = BilingualContrastiveEncoder(n_components=n_components)
    enc.fit(corpus)
    return enc
