# -*- coding: utf-8 -*-
"""证据图上的状态空间搜索模块。

对应课堂报告 3（知识图谱多跳问答中的状态空间搜索：BFS / A* / MCTS），
在 SC-RAG 中负责在证据三元组图上从问题主体搜索到达候选答案的多跳路径，
为最终答案提供可追溯、可解释的证据链。

形式化五元组 (S, s0, A, T, G)：
  S 状态=图谱实体；s0 起点=问题主体；A 动作=带方向关系边；
  T 转移=沿边移动；G 目标=答案实体集合。
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 搜索节点
# ---------------------------------------------------------------------------
@dataclass
class SearchNode:
    entity: str
    parent: Optional["SearchNode"] = None
    in_relation: Optional[str] = None
    direction: str = "fwd"
    depth: int = 0
    g: float = 0.0
    h: float = 0.0
    f: float = 0.0
    visits: int = 0
    value: float = 0.0
    untried: List[Tuple[str, str, str]] = field(default_factory=list)
    children: List["SearchNode"] = field(default_factory=list)


@dataclass
class SearchResult:
    success: bool
    expanded: int
    path_entities: List[str]
    path_relations: List[str]
    path_directions: List[str]

    @property
    def steps(self) -> int:
        return len(self.path_relations)

    @property
    def redundancy(self) -> float:
        if not self.success:
            return 1.0
        if self.expanded <= 0:
            return 0.0
        return 1.0 - (len(self.path_entities) / self.expanded)


# ---------------------------------------------------------------------------
# 启发函数：四个可解释特征
# ---------------------------------------------------------------------------
class Heuristic:
    """由类型失配、关系代价、主题距离、死端风险四个特征线性加权。"""

    DEFAULT_WEIGHTS = np.array([1.0, 1.0, 0.5, 0.3])

    def __init__(self, graph, weights: Optional[Sequence[float]] = None) -> None:
        self.graph = graph
        self.weights = (np.asarray(weights, dtype=float)
                        if weights is not None else self.DEFAULT_WEIGHTS.copy())
        # 关系先验：基于图中各关系出现频率构造（频率越低代价越高）
        rel_counts: Dict[str, int] = {}
        for _h, r, _t in graph.triples:
            rel_counts[r] = rel_counts.get(r, 0) + 1
        max_c = max(rel_counts.values()) if rel_counts else 1
        self.rel_cost: Dict[str, float] = {
            r: 1.0 - c / max_c for r, c in rel_counts.items()
        }
        # 最大度（用于死端特征归一化）
        self.max_degree = max(
            (len(graph.neighbors(e)) for e in graph.entity_type), default=1
        )

    def features(self, node: SearchNode, target_type: str) -> np.ndarray:
        ent = node.entity
        # f1 类型失配
        f1 = 1.0 if self.graph.entity_type.get(ent) != target_type else 0.0
        # f2 关系代价（根节点无入边，取 0）
        f2 = self.rel_cost.get(node.in_relation, 0.0) if node.in_relation else 0.0
        # f3 主题距离：与目标类型实体是否处于同一邻域（简化为两跳内可达性）
        f3 = 0.0 if self._near_target_type(ent, target_type) else 1.0
        # f4 死端风险：度越小风险越高
        deg = len(self.graph.neighbors(ent))
        f4 = 1.0 / (1.0 + deg / max(self.max_degree, 1))
        return np.array([f1, f2, f3, f4])

    def _near_target_type(self, entity: str, target_type: str) -> bool:
        if self.graph.entity_type.get(entity) == target_type:
            return True
        for _r, cand, _d in self.graph.neighbors(entity):
            if self.graph.entity_type.get(cand) == target_type:
                return True
        return False

    def evaluate(self, node: SearchNode, target_type: str) -> float:
        return float(np.dot(self.weights, self.features(node, target_type)))


# ---------------------------------------------------------------------------
# 搜索引擎
# ---------------------------------------------------------------------------
class GraphSearchEngine:
    def __init__(self, graph, depth_limit: int = 6,
                 heuristic_weights: Optional[Sequence[float]] = None) -> None:
        self.graph = graph
        self.depth_limit = depth_limit
        self.heuristic = Heuristic(graph, heuristic_weights)

    # ------------------------------------------------------------------ BFS
    def bfs(self, source: str, target: str) -> SearchResult:
        root = SearchNode(entity=source)
        visited = {source}
        queue: List[SearchNode] = [root]
        expanded = 0
        while queue:
            node = queue.pop(0)
            expanded += 1
            if node.entity == target:
                return self._build_result(node, expanded, True)
            if node.depth >= self.depth_limit:
                continue
            for rel, cand, direction in self.graph.neighbors(node.entity):
                if cand in visited:
                    continue
                visited.add(cand)
                child = SearchNode(entity=cand, parent=node, in_relation=rel,
                                   direction=direction, depth=node.depth + 1,
                                   g=node.g + 1.0)
                node.children.append(child)
                queue.append(child)
        return SearchResult(False, expanded, [], [], [])

    # ------------------------------------------------------------------ A*
    def astar(self, source: str, target: str) -> SearchResult:
        target_type = self.graph.entity_type.get(target, "")
        root = SearchNode(entity=source)
        root.h = self.heuristic.evaluate(root, target_type)
        root.f = root.h
        counter = 0
        open_heap: List[Tuple[float, int, SearchNode]] = [(root.f, counter, root)]
        best_g: Dict[str, float] = {source: 0.0}
        expanded = 0
        while open_heap:
            _f, _c, node = heapq.heappop(open_heap)
            if node.g > best_g.get(node.entity, float("inf")):
                continue  # 过期条目守卫
            expanded += 1
            if node.entity == target:
                return self._build_result(node, expanded, True)
            if node.depth >= self.depth_limit:
                continue
            for rel, cand, direction in self.graph.neighbors(node.entity):
                g2 = node.g + 1.0
                if g2 >= best_g.get(cand, float("inf")):
                    continue
                best_g[cand] = g2
                child = SearchNode(entity=cand, parent=node, in_relation=rel,
                                   direction=direction, depth=node.depth + 1, g=g2)
                child.h = self.heuristic.evaluate(child, target_type)
                child.f = child.g + child.h
                node.children.append(child)
                counter += 1
                heapq.heappush(open_heap, (child.f, counter, child))
        return SearchResult(False, expanded, [], [], [])

    # ----------------------------------------------------------------- MCTS
    def mcts(self, source: str, target: str, n_simulations: int = 220,
             c_uct: float = 1.414, rng: Optional[random.Random] = None) -> SearchResult:
        rng = rng or random.Random(42)
        root = SearchNode(entity=source,
                          untried=list(self.graph.neighbors(source)))
        expanded_set = {source}
        for _ in range(n_simulations):
            node = root
            # 1. 选择
            while not node.untried and node.children:
                node = self._uct_select(node, c_uct)
            # 2. 扩展
            if node.untried and node.depth < self.depth_limit:
                rel, cand, direction = rng.choice(node.untried)
                node.untried = [a for a in node.untried
                                if not (a[0] == rel and a[1] == cand)]
                child = SearchNode(
                    entity=cand, parent=node, in_relation=rel,
                    direction=direction, depth=node.depth + 1,
                    g=node.g + 1.0,
                    untried=list(self.graph.neighbors(cand))
                    if node.depth + 1 < self.depth_limit else [],
                )
                node.children.append(child)
                node = child
                expanded_set.add(cand)
            # 3. 模拟（随机 rollout，约束不重复实体）
            reward = self._rollout(node, target, rng)
            # 4. 回传
            cur: Optional[SearchNode] = node
            while cur is not None:
                cur.visits += 1
                cur.value += reward
                cur = cur.parent

        # 取最常访问子节点沿链返回最佳尝试
        node = root
        if not node.children:
            return SearchResult(False, len(expanded_set), [], [], [])
        while node.children:
            node = max(node.children, key=lambda c: c.visits)
        success = self._entity_reachable(root, target)
        if success:
            # 若目标确实在树中，回溯到目标节点
            target_node = self._find_entity(root, target)
            if target_node is not None:
                return self._build_result(target_node, len(expanded_set), True)
        return SearchResult(False, len(expanded_set), [], [], [])

    def _uct_select(self, node: SearchNode, c_uct: float) -> SearchNode:
        log_n = np.log(max(node.visits, 1))
        best, best_val = None, -float("inf")
        for ch in node.children:
            exploit = ch.value / max(ch.visits, 1)
            explore = c_uct * np.sqrt(log_n / max(ch.visits, 1))
            val = exploit + explore
            if val > best_val:
                best, best_val = ch, val
        return best

    def _rollout(self, node: SearchNode, target: str,
                 rng: random.Random) -> float:
        entity = node.entity
        seen = {entity}
        depth = node.depth
        while depth < self.depth_limit:
            if entity == target:
                return 1.0
            actions = [a for a in self.graph.neighbors(entity)
                       if a[1] not in seen]
            if not actions:
                return 0.0
            _rel, entity, _d = rng.choice(actions)
            seen.add(entity)
            depth += 1
        return 1.0 if entity == target else 0.0

    def _entity_reachable(self, root: SearchNode, target: str) -> bool:
        return self._find_entity(root, target) is not None

    def _find_entity(self, root: SearchNode, target: str) -> Optional[SearchNode]:
        stack = [root]
        while stack:
            n = stack.pop()
            if n.entity == target:
                return n
            stack.extend(n.children)
        return None

    # -------------------------------------------------------------- utilities
    @staticmethod
    def _build_result(node: SearchNode, expanded: int,
                      success: bool) -> SearchResult:
        entities, relations, directions = [], [], []
        cur: Optional[SearchNode] = node
        while cur is not None:
            entities.append(cur.entity)
            if cur.parent is not None:
                relations.append(cur.in_relation)
                directions.append(cur.direction)
            cur = cur.parent
        entities.reverse()
        relations.reverse()
        directions.reverse()
        return SearchResult(success, expanded, entities, relations, directions)


# ---------------------------------------------------------------------------
# 遗传算法优化启发权重（实数编码；锦标赛选择 + BLX-α 交叉 + 高斯变异 + 精英）
# ---------------------------------------------------------------------------
class GeneticWeightOptimizer:
    def __init__(self, graph, tasks: Sequence[Tuple[str, str]],
                 bound: float = 2.5, pop_size: int = 28, n_gen: int = 35,
                 seed: int = 42) -> None:
        self.graph = graph
        self.tasks = list(tasks)
        self.bound = bound
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.rng = random.Random(seed)
        self.history: List[float] = []

    def _fitness(self, weights: np.ndarray) -> float:
        engine = GraphSearchEngine(self.graph, heuristic_weights=weights)
        succ, steps, expanded = 0.0, [], []
        for src, tgt in self.tasks:
            r = engine.astar(src, tgt)
            succ += 1.0 if r.success else 0.0
            steps.append(r.steps)
            expanded.append(r.expanded)
        rate = succ / max(len(self.tasks), 1)
        norm_steps = np.mean(steps) / max(self.depth_baseline(), 1)
        norm_exp = np.mean(expanded) / max(self.expand_baseline(), 1)
        return 2.0 * rate - 0.5 * norm_steps - 0.5 * norm_exp

    def depth_baseline(self) -> float:
        engine = GraphSearchEngine(self.graph)
        return float(np.mean([engine.bfs(s, t).steps
                              for s, t in self.tasks])) or 1.0

    def expand_baseline(self) -> float:
        engine = GraphSearchEngine(self.graph)
        return float(np.mean([engine.bfs(s, t).expanded
                              for s, t in self.tasks])) or 1.0

    def optimize(self) -> Tuple[np.ndarray, float]:
        pop = [np.array([self.rng.uniform(0, self.bound) for _ in range(4)])
               for _ in range(self.pop_size)]
        best_w, best_f = None, -float("inf")
        for _gen in range(self.n_gen):
            scored = [(self._fitness(w), w) for w in pop]
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored[0][0] > best_f:
                best_f, best_w = scored[0][0], scored[0][1].copy()
            self.history.append(best_f)
            elite = [w.copy() for _f, w in scored[:2]]
            children = list(elite)
            while len(children) < self.pop_size:
                p1 = self._tournament(pop)
                p2 = self._tournament(pop)
                child = self._blx(p1, p2)
                child = self._mutate(child)
                children.append(child)
            pop = children
        return best_w, best_f

    def _tournament(self, pop: List[np.ndarray], k: int = 3) -> np.ndarray:
        contenders = self.rng.sample(pop, min(k, len(pop)))
        return max(contenders, key=self._fitness).copy()

    def _blx(self, p1: np.ndarray, p2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        child = np.zeros(4)
        for i in range(4):
            lo, hi = min(p1[i], p2[i]), max(p1[i], p2[i])
            d = max(hi - lo, 1e-3)
            child[i] = self.rng.uniform(lo - alpha * d, hi + alpha * d)
        return np.clip(child, 0, self.bound)

    def _mutate(self, w: np.ndarray, rate: float = 0.25) -> np.ndarray:
        for i in range(4):
            if self.rng.random() < rate:
                w[i] = np.clip(w[i] + self.rng.gauss(0, 0.25), 0, self.bound)
        return w
