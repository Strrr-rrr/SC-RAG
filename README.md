# SC-RAG：面向低资源语言的搜索校准型检索增强推理系统

**Search-Calibrated Retrieval-Augmented Generation for Low-Resource Languages**

一个完全离线、可运行、可复现的人工智能课程综合项目。系统以越南语为低资源语言代表，
针对大语言模型在小语种场景下**事实幻觉严重**、通用 RAG 直接迁移时**跨语言对齐差、
检索召回不准、小知识库噪声占比高**等问题，构建了一条覆盖“知识表示—语义编码—
特征校准—检索重排—路径搜索—生成校验—证据融合”的完整推理链路，并提供 Flask Web 演示。

---

## 一、核心问题与思路

**科学问题**：在低资源语言、知识库规模较小的条件下，如何通过系统化的语义约束与
结构化证据校验，抑制大模型事实幻觉、提升回答的事实正确性与可解释性？

**解决思路（问题—方法—验证）**：

1. 用 RDF 风格证据三元组图组织中—越双语知识（结构化锚点）；
2. 用字符级 n-gram TF-IDF + 截断 SVD 构建双语对比语义编码器，映射到 L2 归一化共享空间；
3. 用特征均值方差校准 + 精准原型锚定，缩小问题与证据的分布漂移；
4. 用对比式重排（图谱一致性 + 困难负样本惩罚）过滤噪声与高迷惑错误文档；
5. 用 BFS / A* / MCTS 在证据图上搜索可追溯的多跳推理路径，并以遗传算法优化启发权重；
6. 用事实一致性校验（语义/覆盖/关系三路信号）拦截幻觉；
7. 用 Dempster-Shafer 证据理论融合多源置信度，输出可信区间。

---

## 二、系统架构

```
越南语问题
   │
   ▼
[1] 双语对比语义编码器  BilingualContrastiveEncoder（TF-IDF + SVD + L2）
   ▼
[2] 特征校准模块         FeatureCalibrator + 精准原型锚定（迁移小样本特征校准）
   ▼
[3] 检索与对比重排        ContrastiveRetriever（图谱一致性 + 困难负样本）
   ▼
[4] 路径搜索             GraphSearchEngine：BFS / A* / MCTS（+ GA 权重优化）
   ▼
[5] 答案生成             AnswerGenerator（抽取式/模板化，可替换为真实 LLM）
   ▼
[6] 事实一致性校验        FactConsistencyVerifier（语义 + 覆盖 + 关系）
   ▼
[7] D-S 证据融合         EvidenceFuser（Dempster 正交和 / Murphy 修正）
   ▼
可信答案 + 置信度 + 可追溯证据链
```

---

## 三、目录结构

```
SC-RAG/
├── app.py                     # Flask Web 服务（前端/后台）
├── requirements.txt
├── core/                      # 核心算法模块
│   ├── knowledge_base.py      # 双语文档库 + 结构化事实 + 证据三元组图
│   ├── encoder.py             # 双语对比语义编码器
│   ├── calibration.py         # 特征校准 + 原型更新 + MMD
│   ├── retriever.py           # 检索 + 对比重排
│   ├── search.py              # BFS/A*/MCTS + 遗传算法
│   ├── generator.py           # 答案生成
│   ├── verifier.py            # 事实一致性校验
│   ├── evidence_fusion.py     # D-S 证据融合
│   └── pipeline.py            # 完整流水线编排
├── data/
│   ├── build_dataset.py       # 500 条越南语问答生成器
│   └── qa_dataset.json
├── experiments/
│   ├── run_experiments.py     # 对比实验 + 消融
│   ├── defense_in_depth.py    # 分层拦截率 + ECE
│   ├── human_eval.py          # 人工评估表
│   └── results/               # 全部实验结果（JSON/CSV）
├── templates/  static/        # Web 前端
└── tests/
    ├── test_pipeline.py       # 14 个单元测试
    └── smoke_test.py
```

---

## 四、安装与运行

```bash
# 1. 安装依赖（建议 Python 3.10+）
pip install -r requirements.txt

# 2.（可选）生成数据集
python -m data.build_dataset

# 3. 启动 Web 系统
python app.py
# 浏览器访问 http://127.0.0.1:5000
```

### 复现实验

```bash
python -m experiments.run_experiments      # 主结果 + 消融
python -m experiments.defense_in_depth     # 分层拦截率 + 置信度校准 ECE
python -m experiments.human_eval           # 人工评估评分表
python -m pytest tests -q                  # 单元测试（14 项）
```

### 推送到 GitHub

先在 GitHub 网页新建一个**空仓库** `SC-RAG`（不要勾选 Initialize with README），然后：

```bash
git remote add origin https://github.com/<你的用户名>/SC-RAG.git
git branch -M main
git push -u origin main
```

推送时按弹窗完成 GitHub 登录（或使用 Personal Access Token 作为密码）。完成后，仓库地址
`https://github.com/<你的用户名>/SC-RAG` 即可填入论文封面与正文。

---

## 五、主要实验结果（340 条越南语事实问答验证集）

| 方法 | 幻觉率/% | 准确率/% | Recall@5/% | 平均扩展节点 |
|---|---|---|---|---|
| 原生大模型（无检索） | 39.12 | 60.88 | — | 0 |
| 普通单语 RAG | 52.94 | 47.06 | 99.41 | 0 |
| CSC-RAG（无搜索/校准） | 0.00 | 100.0 | 99.41 | 0 |
| **SC-RAG / A*-GA（完整系统）** | **0.00** | **100.0** | 99.41 | 2.01 |
| SC-RAG / BFS | 0.00 | 100.0 | 99.41 | 3.32 |
| SC-RAG / MCTS | 0.00 | 100.0 | 99.41 | 5.85 |

**分层纵深防御（对 180 个无防护错误的独立检测率）**：路径搜索 100%、
对比重排 97.78%、事实校验 55.00%；组合检测率 100%；置信度校准误差 **ECE = 0.037**。

> 一个值得注意的发现：**错误的检索证据比不检索更糟**——普通单语 RAG 被高迷惑
> 错误文档误导时，幻觉率（52.94%）甚至高于原生大模型（39.12%），这印证了
> 对检索证据做一致性校验与结构化约束的必要性。

---

## 六、与五次课堂报告的技术映射

| 课堂报告 | 主题 | 在 SC-RAG 中的对应模块 |
|---|---|---|
| 报告 1 | 基于知识图谱的医疗智能问答 | 知识表示层：RDF 三元组图、多跳路径查询 |
| 报告 2 | 智能家居安全异常检测（谓词逻辑/贝叶斯/D-S） | D-S 证据融合、多源置信度 |
| 报告 3 | 多跳问答状态空间搜索（BFS/A*/MCTS + GA） | 路径搜索模块、遗传算法权重优化 |
| 报告 4 | 小样本特征分布校准与原型更新 | 特征校准、原型锚定、MMD |
| 报告 5 | 低资源语言对比式语义约束 RAG（CSC-RAG） | 系统骨架：双语编码、对比重排、事实校验 |

---

## 七、生产环境升级路径

演示版为保证离线可运行，采用轻量近似实现，各模块均可平滑替换而接口不变：

- 编码器：TF-IDF+SVD → **LaBSE / 多语言 MiniLM** 等对比句向量模型；
- 生成器：模板化抽取 → **真实 LLM**（OpenAI 兼容接口），实现检索证据与解码联合；
- 证据图：可接入更大规模知识图谱与图嵌入先验；
- 阈值：引入自动调参与可采纳性约束，减少经验设定。

---

## 八、许可证

仅用于课程教学与学术演示，知识库事实均为公开常识级地理信息。
