# -*- coding: utf-8 -*-
"""低资源语言（越南语）事实问答数据集构建器。

基于知识库的结构化事实，用多组越南语问题模板与措辞变体生成 500 条问答，
固定随机种子保证可复现，并划分训练集（供遗传算法优化等）与验证集（供对比评测）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.knowledge_base import KnowledgeBase  # noqa: E402


# 国家类主体的问题模板（{r}=关系越南语，{s}=主体）
COUNTRY_TEMPLATES = [
    "{r} của {s} là gì?",
    "{s} có {r} là gì?",
    "Cho hỏi {r} của {s}?",
    "{r} của {s} tên là gì?",
    "Bạn có biết {r} của {s} là gì không?",
    "Hãy cho biết {r} của {s}.",
    "{s}: {r} là gì?",
    "Theo bạn, {r} của {s} là gì?",
    "Xin hỏi, {r} của {s} là gì ạ?",
    "{r} của {s} được gọi là gì?",
    "Đâu là {r} của {s}?",
    "Tôi muốn biết {r} của {s}.",
    "{r} của {s} chính là gì?",
    "Có thể cho tôi biết {r} của {s} không?",
    "Nhờ bạn giải đáp, {r} của {s}?",
]

# 世界地理极值类主体的专用模板（subject = "Thế giới"）
WORLD_TEMPLATES = [
    "{r} trên thế giới là gì?",
    "Trên thế giới, {r} là gì?",
    "Cho biết {r} trên thế giới?",
    "Theo bạn, {r} trên thế giới là gì?",
    "{r} của thế giới tên là gì?",
    "Bạn có biết {r} trên thế giới là gì không?",
    "Hãy cho tôi biết {r} trên thế giới.",
    "Xin hỏi {r} trên thế giới là gì ạ?",
    "Trên thế giới thì {r} là gì?",
    "Đâu là {r} trên thế giới?",
    "Tôi muốn biết {r} trên thế giới.",
    "{r} trên thế giới được gọi là gì?",
    "Có thể nói cho tôi biết {r} trên thế giới không?",
    "Nhờ bạn cho hay, {r} trên thế giới?",
    "Trên thế giới, {r} chính là gì?",
]


def build(n_total: int = 500, train_ratio: float = 0.32, seed: int = 42):
    kb = KnowledgeBase()
    rng = random.Random(seed)
    samples = []

    # 每个事实轮询生成问题，直到达到目标数量
    fact_cycle = list(kb.facts)
    idx = {f.fid: 0 for f in kb.facts}
    while len(samples) < n_total:
        fact = fact_cycle[len(samples) % len(fact_cycle)]
        templates = (WORLD_TEMPLATES if fact.subject_vi == "Thế giới"
                     else COUNTRY_TEMPLATES)
        tpl = templates[idx[fact.fid] % len(templates)]
        idx[fact.fid] += 1
        question = tpl.format(r=fact.relation_vi, s=fact.subject_vi)
        # 首字母大写
        question = question[0].upper() + question[1:]
        samples.append({
            "qid": f"Q{len(samples) + 1:04d}",
            "fact_id": fact.fid,
            "question": question,
            "gold_answer": fact.answer_vi,
            "gold_doc": fact.fid,
            "subject_vi": fact.subject_vi,
            "relation": fact.relation,
            "distractors": fact.distractors,
        })

    rng.shuffle(samples)
    n_train = int(round(n_total * train_ratio))
    dataset = {
        "meta": {
            "language": "Vietnamese",
            "total": n_total,
            "train_size": n_train,
            "validation_size": n_total - n_train,
            "seed": seed,
            "knowledge_docs": len(kb.documents),
            "noise_docs": kb.noise_doc_count(),
        },
        "train": samples[:n_train],
        "validation": samples[n_train:],
    }
    return dataset


def main():
    out = Path(__file__).resolve().parent / "qa_dataset.json"
    dataset = build()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"已生成数据集: {out}")
    print(f"总数 {dataset['meta']['total']}, 训练 {dataset['meta']['train_size']}, "
          f"验证 {dataset['meta']['validation_size']}")
    # 打印样例
    for s in dataset["validation"][:3]:
        print(f"  {s['qid']}: {s['question']} -> {s['gold_answer']}")


if __name__ == "__main__":
    main()
