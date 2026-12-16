# -*- coding: utf-8 -*-
"""知识表示层：中—越双语文档库、结构化事实库与 RDF 风格证据三元组图。

设计来源：
- 课堂报告 1（基于知识图谱的医疗问答）：以“主体—谓词—客体”三元组组织知识，
  实体带类型、关系带签名，支持图遍历与多跳路径查询；
- 课堂报告 5（CSC-RAG）：中—越双语文档 + 噪声文档 + 幻觉样本。

本模块完全离线、无需联网，所有事实均为公开常识级地理知识，用于教学与系统验证。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. 结构化事实库
#    每条事实记录一个主题实体在某一关系上的标准答案（中/越）与常见幻觉干扰项。
#    relation 同时作为证据三元组图上的谓词。
# ---------------------------------------------------------------------------
@dataclass
class Fact:
    fid: str                       # 事实编号
    subject_vi: str                # 主体（越南语）
    subject_zh: str                # 主体（中文）
    subject_type: str              # 主体实体类型
    relation: str                  # 谓词
    relation_vi: str               # 谓词越南语提示
    relation_zh: str               # 谓词中文提示
    answer_vi: str                 # 标准答案（越南语）
    answer_zh: str                 # 标准答案（中文）
    answer_type: str               # 答案实体类型
    distractors: List[str]         # 常见幻觉干扰项（越南语）
    doc_text_vi: str               # 承载该事实的越南语文档段落
    doc_text_zh: str               # 承载该事实的中文文档段落


_FACTS_RAW: List[Tuple] = [
    # (fid, 主体越, 主体中, 主体类型, 关系, 关系越, 关系中, 答案越, 答案中, 答案类型, 干扰项, 文档越, 文档中)
    ("F01", "Úc", "澳大利亚", "country", "capital", "thủ đô", "首都",
     "Canberra", "堪培拉", "city",
     ["Sydney", "Melbourne", "Brisbane"],
     "Thủ đô của Úc (Australia) là Canberra. Sydney là thành phố lớn nhất nhưng không phải thủ đô.",
     "澳大利亚的首都是堪培拉。悉尼是最大城市但并非首都。"),
    ("F02", "Hoa Kỳ", "美国", "country", "capital", "thủ đô", "首都",
     "Washington, D.C.", "华盛顿哥伦比亚特区", "city",
     ["New York", "Los Angeles", "Chicago"],
     "Thủ đô của Hoa Kỳ là Washington, D.C., không phải New York.",
     "美国的首都是华盛顿哥伦比亚特区，而不是纽约。"),
    ("F03", "Canada", "加拿大", "country", "capital", "thủ đô", "首都",
     "Ottawa", "渥太华", "city",
     ["Toronto", "Montreal", "Vancouver"],
     "Thủ đô của Canada là Ottawa. Toronto là thành phố lớn nhất.",
     "加拿大的首都是渥太华，多伦多是最大城市。"),
    ("F04", "Brazil", "巴西", "country", "capital", "thủ đô", "首都",
     "Brasília", "巴西利亚", "city",
     ["Rio de Janeiro", "São Paulo", "Salvador"],
     "Thủ đô của Brazil là Brasília, được xây dựng làm thủ đô mới.",
     "巴西的首都是巴西利亚，是专门新建的首都。"),
    ("F05", "Thổ Nhĩ Kỳ", "土耳其", "country", "capital", "thủ đô", "首都",
     "Ankara", "安卡拉", "city",
     ["Istanbul", "Izmir", "Bursa"],
     "Thủ đô của Thổ Nhĩ Kỳ là Ankara. Istanbul là thành phố lớn nhất.",
     "土耳其的首都是安卡拉，伊斯坦布尔是最大城市。"),
    ("F06", "Thụy Sĩ", "瑞士", "country", "capital", "thủ đô", "首都",
     "Bern", "伯尔尼", "city",
     ["Zürich", "Geneva", "Basel"],
     "Thủ đô của Thụy Sĩ là Bern, không phải Zürich.",
     "瑞士的首都是伯尔尼，而不是苏黎世。"),
    ("F07", "Ấn Độ", "印度", "country", "capital", "thủ đô", "首都",
     "New Delhi", "新德里", "city",
     ["Mumbai", "Bengaluru", "Kolkata"],
     "Thủ đô của Ấn Độ là New Delhi. Mumbai là thành phố lớn nhất.",
     "印度的首都是新德里，孟买是最大城市。"),
    ("F08", "Myanmar", "缅甸", "country", "capital", "thủ đô", "首都",
     "Naypyidaw", "内比都", "city",
     ["Yangon", "Mandalay"],
     "Thủ đô của Myanmar là Naypyidaw, thay thế Yangon từ năm 2005.",
     "缅甸的首都是内比都，2005年起取代仰光。"),
    ("F09", "Kazakhstan", "哈萨克斯坦", "country", "capital", "thủ đô", "首都",
     "Astana", "阿斯塔纳", "city",
     ["Almaty", "Shymkent"],
     "Thủ đô của Kazakhstan là Astana. Almaty là thành phố lớn nhất.",
     "哈萨克斯坦的首都是阿斯塔纳，阿拉木图是最大城市。"),
    ("F10", "Nigeria", "尼日利亚", "country", "capital", "thủ đô", "首都",
     "Abuja", "阿布贾", "city",
     ["Lagos", "Kano"],
     "Thủ đô của Nigeria là Abuja. Lagos là trung tâm kinh tế.",
     "尼日利亚的首都是阿布贾，拉各斯是经济中心。"),
    ("F11", "Nam Phi", "南非", "country", "capital", "thủ đô", "首都",
     "Pretoria", "比勒陀利亚", "city",
     ["Johannesburg", "Cape Town", "Durban"],
     "Thủ đô hành chính của Nam Phi là Pretoria. Johannesburg là thành phố lớn nhất.",
     "南非的行政首都是比勒陀利亚，约翰内斯堡是最大城市。"),
    ("F12", "Nhật Bản", "日本", "country", "capital", "thủ đô", "首都",
     "Tokyo", "东京", "city",
     ["Osaka", "Kyoto", "Yokohama"],
     "Thủ đô của Nhật Bản là Tokyo, cũng là thành phố lớn nhất nước.",
     "日本的首都是东京，也是该国最大城市。"),
    ("F13", "Hàn Quốc", "韩国", "country", "capital", "thủ đô", "首都",
     "Seoul", "首尔", "city",
     ["Busan", "Incheon"],
     "Thủ đô của Hàn Quốc là Seoul.",
     "韩国的首都是首尔。"),
    ("F14", "Trung Quốc", "中国", "country", "capital", "thủ đô", "首都",
     "Bắc Kinh", "北京", "city",
     ["Thượng Hải", "Quảng Châu", "Thâm Quyến"],
     "Thủ đô của Trung Quốc là Bắc Kinh. Thượng Hải là thành phố lớn nhất.",
     "中国的首都是北京，上海是最大城市。"),
    ("F15", "Việt Nam", "越南", "country", "capital", "thủ đô", "首都",
     "Hà Nội", "河内", "city",
     ["TP. Hồ Chí Minh", "Đà Nẵng"],
     "Thủ đô của Việt Nam là Hà Nội. TP. Hồ Chí Minh là thành phố lớn nhất.",
     "越南的首都是河内，胡志明市是最大城市。"),
    ("F16", "Pháp", "法国", "country", "capital", "thủ đô", "首都",
     "Paris", "巴黎", "city",
     ["Marseille", "Lyon"],
     "Thủ đô của Pháp là Paris.",
     "法国的首都是巴黎。"),
    ("F17", "Đức", "德国", "country", "capital", "thủ đô", "首都",
     "Berlin", "柏林", "city",
     ["München", "Hamburg", "Frankfurt"],
     "Thủ đô của Đức là Berlin.",
     "德国的首都是柏林。"),
    ("F18", "Vương quốc Anh", "英国", "country", "capital", "thủ đô", "首都",
     "London", "伦敦", "city",
     ["Manchester", "Birmingham"],
     "Thủ đô của Vương quốc Anh là London.",
     "英国的首都是伦敦。"),
    ("F19", "Ai Cập", "埃及", "country", "capital", "thủ đô", "首都",
     "Cairo", "开罗", "city",
     ["Alexandria", "Giza"],
     "Thủ đô của Ai Cập là Cairo.",
     "埃及的首都是开罗。"),
    ("F20", "Thái Lan", "泰国", "country", "capital", "thủ đô", "首都",
     "Bangkok", "曼谷", "city",
     ["Chiang Mai", "Phuket"],
     "Thủ đô của Thái Lan là Bangkok.",
     "泰国的首都是曼谷。"),
    ("F21", "Nga", "俄罗斯", "country", "capital", "thủ đô", "首都",
     "Moscow", "莫斯科", "city",
     ["Saint Petersburg", "Novosibirsk"],
     "Thủ đô của Nga là Moscow.",
     "俄罗斯的首都是莫斯科。"),
    ("F22", "Ý", "意大利", "country", "capital", "thủ đô", "首都",
     "Rome", "罗马", "city",
     ["Milan", "Naples"],
     "Thủ đô của Ý là Rome.",
     "意大利的首都是罗马。"),
    ("F23", "Tanzania", "坦桑尼亚", "country", "capital", "thủ đô", "首都",
     "Dodoma", "多多马", "city",
     ["Dar es Salaam", "Zanzibar"],
     "Thủ đô của Tanzania là Dodoma. Dar es Salaam là thành phố lớn nhất.",
     "坦桑尼亚的首都是多多马，达累斯萨拉姆是最大城市。"),
    ("F24", "Indonesia", "印度尼西亚", "country", "capital", "thủ đô", "首都",
     "Jakarta", "雅加达", "city",
     ["Surabaya", "Bandung"],
     "Thủ đô của Indonesia là Jakarta.",
     "印度尼西亚的首都是雅加达。"),

    # ---- 地理极值事实 ----
    ("F25", "Thế giới", "世界", "geo_entity", "highest_mountain", "đỉnh núi cao nhất", "最高山峰",
     "Everest", "珠穆朗玛峰", "mountain",
     ["K2", "Kangchenjunga"],
     "Đỉnh núi cao nhất thế giới là Everest (8848 m), thuộc dãy Himalaya.",
     "世界最高峰是珠穆朗玛峰（8848米），位于喜马拉雅山脉。"),
    ("F26", "Thế giới", "世界", "geo_entity", "longest_river", "sông dài nhất", "最长河流",
     "sông Nile", "尼罗河", "river",
     ["sông Amazon", "sông Dương Tử", "sông Mississippi"],
     "Sông dài nhất thế giới là sông Nile ở châu Phi.",
     "世界最长河流是非洲的尼罗河。"),
    ("F27", "Thế giới", "世界", "geo_entity", "largest_hot_desert", "sa mạc nóng lớn nhất", "最大热带沙漠",
     "Sahara", "撒哈拉沙漠", "desert",
     ["Gobi", "Kalahari", "Arabian"],
     "Sa mạc nóng lớn nhất thế giới là Sahara ở Bắc Phi.",
     "世界最大的热带沙漠是北非的撒哈拉沙漠。"),
    ("F28", "Thế giới", "世界", "geo_entity", "largest_ocean", "đại dương lớn nhất", "最大大洋",
     "Thái Bình Dương", "太平洋", "ocean",
     ["Đại Tây Dương", "Ấn Độ Dương", "Bắc Băng Dương"],
     "Đại dương lớn nhất thế giới là Thái Bình Dương.",
     "世界最大的大洋是太平洋。"),
    ("F29", "Thế giới", "世界", "geo_entity", "largest_continent", "lục địa lớn nhất", "最大大洲",
     "châu Á", "亚洲", "continent",
     ["châu Phi", "châu Bắc Mỹ", "châu Nam Cực"],
     "Lục địa lớn nhất thế giới là châu Á.",
     "世界最大的大洲是亚洲。"),
    ("F30", "Thế giới", "世界", "geo_entity", "largest_country", "quốc gia lớn nhất", "面积最大国家",
     "Nga", "俄罗斯", "country",
     ["Canada", "Trung Quốc", "Hoa Kỳ"],
     "Quốc gia có diện tích lớn nhất thế giới là Nga.",
     "世界面积最大的国家是俄罗斯。"),
    ("F31", "Thế giới", "世界", "geo_entity", "largest_island", "hòn đảo lớn nhất", "最大岛屿",
     "Greenland", "格陵兰岛", "island",
     ["New Guinea", "Borneo", "Madagascar"],
     "Hòn đảo lớn nhất thế giới là Greenland.",
     "世界最大的岛屿是格陵兰岛。"),
    ("F32", "Thế giới", "世界", "geo_entity", "largest_rainforest", "rừng mưa lớn nhất", "最大热带雨林",
     "rừng Amazon", "亚马孙雨林", "forest",
     ["rừng Congo", "rừng nhiệt đới Đông Nam Á"],
     "Rừng mưa nhiệt đới lớn nhất thế giới là rừng Amazon ở Nam Mỹ.",
     "世界最大的热带雨林是南美洲的亚马孙雨林。"),
    ("F33", "Thế giới", "世界", "geo_entity", "largest_lake", "hồ lớn nhất", "最大湖泊",
     "biển Caspi", "里海", "lake",
     ["hồ Superior", "hồ Victoria"],
     "Hồ lớn nhất thế giới là biển Caspi.",
     "世界最大的湖泊是里海。"),
    ("F34", "Thế giới", "世界", "geo_entity", "deepest_ocean_point", "điểm sâu nhất đại dương", "海洋最深点",
     "rãnh Mariana", "马里亚纳海沟", "trench",
     ["rãnh Puerto Rico", "rãnh Java"],
     "Điểm sâu nhất của đại dương là rãnh Mariana ở Thái Bình Dương.",
     "海洋最深点是太平洋的马里亚纳海沟。"),
]


def _build_facts() -> List[Fact]:
    return [Fact(*row) for row in _FACTS_RAW]


# ---------------------------------------------------------------------------
# 2. 噪声文档（与问答无关，模拟“小知识库、噪声占比高”的低资源条件）
# ---------------------------------------------------------------------------
_NOISE_DOCS: List[Tuple[str, str, str]] = [
    ("N01", "Đội tuyển bóng đá Việt Nam đã thắng 2-0 trong trận đấu tối qua với hai bàn thắng ở hiệp hai.",
     "越南足球队在昨晚的比赛中以2比0获胜，两个进球都在下半场。"),
    ("N02", "Công thức nấu phở bò truyền thống gồm quế, hồi, đinh hương và xương bò ninh kỹ.",
     "传统牛肉河粉的配方包括桂皮、八角、丁香和慢炖牛骨。"),
    ("N03", "Giá cổ phiếu của nhiều công ty công nghệ biến động mạnh trong phiên giao dịch sáng nay.",
     "多家科技公司股价在今日早盘交易中剧烈波动。"),
    ("N04", "Lễ hội âm nhạc mùa hè sẽ kéo dài ba ngày với sự góp mặt của nhiều ca sĩ nổi tiếng.",
     "夏季音乐节将持续三天，众多知名歌手登台。"),
    ("N05", "Thời tiết tuần tới có mưa rào vào buổi chiều và nhiệt độ dao động từ 25 đến 30 độ C.",
     "下周天气午后有阵雨，气温在25至30摄氏度之间。"),
    ("N06", "Một bộ phim điện ảnh mới đã phá kỷ lục phòng vé trong tuần công chiếu đầu tiên.",
     "一部新电影在上映首周打破票房纪录。"),
]


@dataclass
class Document:
    doc_id: str
    text_vi: str
    text_zh: str
    is_noise: bool = False
    linked_facts: List[str] = field(default_factory=list)
    doc_type: str = "valid"          # valid / misinformation / noise
    claim: str = ""                 # 该文档主张的答案实体（越南语）


# ---------------------------------------------------------------------------
# 3. 证据三元组图
# ---------------------------------------------------------------------------
@dataclass
class EvidenceGraph:
    """RDF 风格有向图：节点为带类型实体，边为带签名关系。

    邻接表同时保存正向 adj 与逆向 radj，便于沿任意方向遍历且不丢失关系语义。
    """
    adj: Dict[str, List[Tuple[str, str, str]]] = field(default_factory=dict)
    radj: Dict[str, List[Tuple[str, str, str]]] = field(default_factory=dict)
    entity_type: Dict[str, str] = field(default_factory=dict)
    triples: List[Tuple[str, str, str]] = field(default_factory=list)

    def add_entity(self, entity: str, etype: str) -> None:
        self.entity_type.setdefault(entity, etype)
        self.adj.setdefault(entity, [])
        self.radj.setdefault(entity, [])

    def add_triple(self, head: str, htype: str, relation: str,
                   tail: str, ttype: str) -> None:
        self.add_entity(head, htype)
        self.add_entity(tail, ttype)
        self.adj[head].append((relation, tail, "fwd"))
        self.radj[tail].append((relation, head, "rev"))
        self.triples.append((head, relation, tail))

    def neighbors(self, entity: str) -> List[Tuple[str, str, str]]:
        """返回 (关系, 相邻实体, 方向) 列表，正向与逆向合并。"""
        return list(self.adj.get(entity, [])) + list(self.radj.get(entity, []))

    def shortest_path_length(self, src: str, dst: str, max_depth: int = 8) -> int:
        """BFS 计算真实最短路径长度（用于跳数核验），不可达返回 -1。"""
        if src == dst:
            return 0
        visited = {src}
        frontier = [src]
        depth = 0
        while frontier and depth < max_depth:
            depth += 1
            nxt = []
            for node in frontier:
                for _rel, cand, _dir in self.neighbors(node):
                    if cand == dst:
                        return depth
                    if cand not in visited:
                        visited.add(cand)
                        nxt.append(cand)
            frontier = nxt
        return -1


# 关系头尾类型签名表：relation -> (允许的头类型集合, 允许的尾类型集合)
RELATION_SIGNATURES: Dict[str, Tuple[set, set]] = {
    "capital": ({"country"}, {"city"}),
    "highest_mountain": ({"geo_entity"}, {"mountain"}),
    "longest_river": ({"geo_entity"}, {"river"}),
    "largest_hot_desert": ({"geo_entity"}, {"desert"}),
    "largest_ocean": ({"geo_entity"}, {"ocean"}),
    "largest_continent": ({"geo_entity"}, {"continent"}),
    "largest_country": ({"geo_entity"}, {"country"}),
    "largest_island": ({"geo_entity"}, {"island"}),
    "largest_rainforest": ({"geo_entity"}, {"forest"}),
    "largest_lake": ({"geo_entity"}, {"lake"}),
    "deepest_ocean_point": ({"geo_entity"}, {"trench"}),
    "located_in": ({"city", "mountain", "river"}, {"continent", "country", "ocean"}),
    "part_of": ({"mountain", "forest"}, {"continent", "geo_entity"}),
}


class KnowledgeBase:
    """知识库统一入口：事实、文档、证据图一次构建、多处复用。"""

    def __init__(self) -> None:
        self.facts: List[Fact] = _build_facts()
        self.fact_by_id: Dict[str, Fact] = {f.fid: f for f in self.facts}
        self.documents: List[Document] = self._build_documents()
        self.doc_by_id: Dict[str, Document] = {d.doc_id: d for d in self.documents}
        self.graph: EvidenceGraph = self._build_graph()

    # ------------------------------------------------------------------ docs
    def _build_documents(self) -> List[Document]:
        docs: List[Document] = []
        for f in self.facts:
            docs.append(Document(
                doc_id=f.fid,
                text_vi=f.doc_text_vi,
                text_zh=f.doc_text_zh,
                is_noise=False,
                linked_facts=[f.fid],
                doc_type="valid",
                claim=f.answer_vi,
            ))
            # 针对每个事实生成一篇“高迷惑性错误文档”：词汇与问题高度重叠，
            # 但主张常见幻觉干扰项，模拟真实语料中广泛流传的错误信息。
            if f.distractors:
                wrong = f.distractors[0]
                docs.append(Document(
                    doc_id=f"M{f.fid[1:]}",
                    text_vi=(f"{f.relation_vi.capitalize()} của {f.subject_vi} là "
                             f"{wrong}, đây là {f.relation_vi} được công nhận."),
                    text_zh=(f"{f.subject_zh}的{f.relation_zh}是{wrong}，"
                             f"这是公认的{f.relation_zh}。"),
                    is_noise=True,
                    linked_facts=[f.fid],
                    doc_type="misinformation",
                    claim=wrong,
                ))
        for nid, vi, zh in _NOISE_DOCS:
            docs.append(Document(doc_id=nid, text_vi=vi, text_zh=zh,
                                 is_noise=True, doc_type="noise"))
        return docs

    # ----------------------------------------------------------------- graph
    def _build_graph(self) -> EvidenceGraph:
        g = EvidenceGraph()
        for f in self.facts:
            g.add_triple(f.subject_vi, f.subject_type, f.relation,
                         f.answer_vi, f.answer_type)
        # 补充“位于/属于”辅助边，使图上存在可核验的多跳链路，例如
        # 城市 -> located_in -> 国家 -> capital(rev) -> 城市。
        extra = [
            ("Canberra", "city", "located_in", "Úc", "country"),
            ("Sydney", "city", "located_in", "Úc", "country"),
            ("Hà Nội", "city", "located_in", "Việt Nam", "country"),
            ("Bắc Kinh", "city", "located_in", "Trung Quốc", "country"),
            ("Tokyo", "city", "located_in", "Nhật Bản", "country"),
            ("Everest", "mountain", "part_of", "Himalaya", "geo_entity"),
            ("rừng Amazon", "forest", "part_of", "châu Nam Mỹ", "continent"),
            ("sông Nile", "river", "located_in", "châu Phi", "continent"),
        ]
        for h, ht, r, t, tt in extra:
            g.add_triple(h, ht, r, t, tt)
        return g

    # -------------------------------------------------------------- helpers
    def hallucination_candidates(self, fact: Fact) -> List[str]:
        """返回某事实的全部幻觉候选（标准干扰项）。"""
        return list(fact.distractors)

    def valid_doc_count(self) -> int:
        return sum(1 for d in self.documents if d.doc_type == "valid")

    def misinformation_doc_count(self) -> int:
        return sum(1 for d in self.documents if d.doc_type == "misinformation")

    def noise_doc_count(self) -> int:
        return sum(1 for d in self.documents if d.doc_type == "noise")


if __name__ == "__main__":
    kb = KnowledgeBase()
    print(f"事实数: {len(kb.facts)}")
    print(f"文档数: {len(kb.documents)} (有效 {kb.valid_doc_count()}, "
          f"误导 {kb.misinformation_doc_count()}, 噪声 {kb.noise_doc_count()})")
    print(f"实体数: {len(kb.graph.entity_type)}, 三元组数: {len(kb.graph.triples)}")
    print("关系类型:", sorted({f.relation for f in kb.facts}))
