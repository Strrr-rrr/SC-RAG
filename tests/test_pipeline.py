# -*- coding: utf-8 -*-
"""SC-RAG 单元测试，可直接运行：python tests/test_pipeline.py"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from core.calibration import (
    EvidencePrototypeStore,
    FeatureCalibrator,
    mmd_rbf,
)
from core.encoder import build_encoder_from_kb
from core.evidence_fusion import EvidenceFuser, combine_all
from core.knowledge_base import KnowledgeBase
from core.pipeline import PipelineConfig, SCRAGPipeline
from core.retriever import ContrastiveRetriever
from core.search import GraphSearchEngine
from core.verifier import FactConsistencyVerifier


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()

    def test_counts(self):
        self.assertEqual(len(self.kb.facts), 34)
        self.assertGreater(self.kb.valid_doc_count(), 0)
        self.assertGreater(self.kb.misinformation_doc_count(), 0)
        self.assertGreater(self.kb.noise_doc_count(), 0)

    def test_graph_triples(self):
        self.assertGreater(len(self.kb.graph.triples), 30)
        # 正确实体在图上应一跳可达
        d = self.kb.graph.shortest_path_length("Úc", "Canberra")
        self.assertEqual(d, 1)


class TestEncoder(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        self.enc = build_encoder_from_kb(self.kb)

    def test_normalized(self):
        v = self.enc.encode_one("Thủ đô của Úc là gì?")
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_similarity_order(self):
        # 同义问题应比无关问题更相似
        a = self.enc.encode_one("Thủ đô của Úc là gì?")
        b = self.enc.encode_one("Úc có thủ đô là gì?")
        c = self.enc.encode_one("Công thức nấu phở bò truyền thống.")
        self.assertGreater(float(a @ b), float(a @ c))


class TestCalibration(unittest.TestCase):
    def test_calibrator(self):
        rng = np.random.RandomState(0)
        support = rng.normal(size=(10, 16))
        cal = FeatureCalibrator().fit(support)
        out = cal.calibrate(rng.normal(size=(3, 16)))
        self.assertEqual(out.shape, (3, 16))
        for row in out:
            self.assertAlmostEqual(float(np.linalg.norm(row)), 1.0, places=5)

    def test_mmd_nonneg(self):
        x = np.random.RandomState(1).normal(size=(8, 8))
        y = np.random.RandomState(2).normal(size=(8, 8))
        self.assertGreaterEqual(mmd_rbf(x, y), 0.0)

    def test_prototype(self):
        v = np.random.RandomState(3).normal(size=(4, 8))
        store = EvidencePrototypeStore()
        p = store.initialize("t", v)
        p2 = store.update("t", v[0], 0.8)
        self.assertEqual(p2.shape, (8,))


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        self.enc = build_encoder_from_kb(self.kb)
        self.retriever = ContrastiveRetriever(self.kb, self.enc)

    def test_rerank_top_valid(self):
        q = self.enc.encode_one("Thủ đô của Úc là gì?")
        ranked = self.retriever.retrieve_reranked(q)
        self.assertTrue(all(r.doc_type != "noise" for r in ranked))
        self.assertEqual(ranked[0].doc_id, "F01")


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        engine = GraphSearchEngine(self.kb.graph)
        self.engine = engine

    def test_bfs_astar_agree(self):
        b = self.engine.bfs("Úc", "Canberra")
        a = self.engine.astar("Úc", "Canberra")
        self.assertTrue(b.success and a.success)
        self.assertEqual(b.path_entities, ["Úc", "Canberra"])

    def test_mcts(self):
        import random
        m = self.engine.mcts("Úc", "Canberra", n_simulations=100,
                             rng=random.Random(7))
        self.assertTrue(m.success)


class TestVerifier(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        self.enc = build_encoder_from_kb(self.kb)
        self.verifier = FactConsistencyVerifier(self.enc)

    def test_correct_pass(self):
        fact = self.kb.fact_by_id["F01"]
        hits = ContrastiveRetriever(self.kb, self.enc).retrieve_reranked(
            self.enc.encode_one("Thủ đô của Úc là gì?"))
        r = self.verifier.verify("Canberra", fact, hits)
        self.assertEqual(r.verdict, "pass")

    def test_wrong_block_or_signal(self):
        fact = self.kb.fact_by_id["F01"]
        raw = ContrastiveRetriever(self.kb, self.enc).retrieve_raw(
            self.enc.encode_one("Thủ đô của Úc là gì?"))
        r = self.verifier.verify("Sydney", fact, raw)
        self.assertEqual(r.error_type, "relation_conflict")
        self.assertGreater(r.hallucination_prob, r_semantic_placeholder := 0.2)


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        self.enc = build_encoder_from_kb(self.kb)

    def test_full_pipeline_correct(self):
        pipe = SCRAGPipeline(
            kb=self.kb, encoder=self.enc,
            config=PipelineConfig(name="SC-RAG", search_method="astar"))
        fact = self.kb.fact_by_id["F01"]
        r = pipe.run("Thủ đô của Úc là gì?", fact)
        self.assertTrue(r.is_correct)
        self.assertFalse(r.is_hallucination)

    def test_fusion(self):
        fuser = EvidenceFuser()
        r = fuser.fuse(0.8, True, 0.7, 0.05)
        self.assertGreater(r.belief_correct, r.belief_hallucinated)


if __name__ == "__main__":
    unittest.main(verbosity=2)
