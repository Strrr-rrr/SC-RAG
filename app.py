# -*- coding: utf-8 -*-
"""SC-RAG Web 应用（前端/后台）。

启动：python app.py，然后浏览器访问 http://127.0.0.1:5000
接口：
  GET  /              系统主页（检索增强推理可视化界面）
  GET  /api/examples  示例问题
  POST /api/ask       输入越南语问题，返回完整流水线的结构化推理结果
"""
from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from core.knowledge_base import KnowledgeBase
from core.pipeline import PipelineConfig, SCRAGPipeline

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)

KB = KnowledgeBase()
PIPE = SCRAGPipeline(kb=KB, config=PipelineConfig(
    name="SC-RAG", search_method="astar"))

# 问题 -> fact 的索引（数据集精确匹配 + 主体关键词兜底）
_Q2FACT = {}
with open(ROOT / "data" / "qa_dataset.json", encoding="utf-8") as f:
    _DS = json.load(f)
for split in ("train", "validation"):
    for s in _DS[split]:
        _Q2FACT[s["question"].strip().lower()] = s["fact_id"]


def resolve_fact(question: str):
    q = question.strip().lower()
    if q in _Q2FACT:
        return KB.fact_by_id[_Q2FACT[q]]
    # 主体关键词匹配
    for fact in KB.facts:
        if fact.subject_vi.lower() in q:
            return fact
    # 兜底：检索 top1 关联事实
    qv = PIPE.encoder.encode_one(question)
    top = PIPE.retriever.retrieve_raw(qv)[0]
    return KB.fact_by_id[top.linked_facts[0]]


def serialize(result) -> dict:
    return {
        "question": result.question,
        "gold_answer": result.gold_answer,
        "candidate_answer": result.candidate_answer,
        "final_answer": result.final_answer,
        "is_correct": result.is_correct,
        "is_hallucination": result.is_hallucination,
        "retrieved_ids": result.retrieved_ids,
        "recall_hit": result.recall_hit,
        "search": {
            "method": result.search_method,
            "success": result.search_success,
            "relation_path_ok": result.relation_path_ok,
            "expanded": result.search_expanded,
            "path": result.search_path,
        },
        "verification": result.verification,
        "fusion": result.fusion,
        "mmd": result.mmd,
        "latency_ms": round(result.latency_ms, 3),
        "stages": result.stages,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/examples")
def examples():
    qs = [
        "Thủ đô của Úc là gì?",
        "Thủ đô của Canada là gì?",
        "Đỉnh núi cao nhất trên thế giới là gì?",
        "Đại dương lớn nhất thế giới là gì?",
        "Thủ đô của Thổ Nhĩ Kỳ là gì?",
    ]
    return jsonify(qs)


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is empty"}), 400
    fact = resolve_fact(question)
    result = PIPE.run(question, fact)
    return jsonify(serialize(result))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
