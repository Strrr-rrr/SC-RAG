// SC-RAG 前端交互与流水线渲染
const questionInput = document.getElementById("question");
const askBtn = document.getElementById("askBtn");
const resultBox = document.getElementById("result");

async function loadExamples() {
    const resp = await fetch("/api/examples");
    const list = await resp.json();
    const box = document.getElementById("examples");
    list.forEach((q) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = q;
        chip.onclick = () => { questionInput.value = q; runQuery(); };
        box.appendChild(chip);
    });
}

async function runQuery() {
    const question = questionInput.value.trim();
    if (!question) return;
    askBtn.disabled = true;
    askBtn.textContent = "Đang suy luận...";
    try {
        const resp = await fetch("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question }),
        });
        const data = await resp.json();
        if (data.error) { alert(data.error); return; }
        render(data);
    } finally {
        askBtn.disabled = false;
        askBtn.textContent = "Gửi / 推理";
    }
}

function render(d) {
    resultBox.classList.remove("hidden");

    const badge = document.getElementById("statusBadge");
    badge.className = "badge " + (d.is_correct ? "ok" : "err");
    badge.textContent = d.is_correct ? "✓ 事实正确" : "✗ 幻觉";

    document.getElementById("finalAnswer").textContent = d.final_answer;
    document.getElementById("goldAnswer").textContent = d.gold_answer;
    document.getElementById("candidateAnswer").textContent = d.candidate_answer;
    document.getElementById("confidence").textContent =
        d.fusion ? (d.fusion.plausibility_correct * 100).toFixed(1) + "%" : "—";
    document.getElementById("latency").textContent = d.latency_ms + " ms";

    // 推理路径
    const pathView = document.getElementById("pathView");
    pathView.innerHTML = "";
    if (d.search.path && d.search.path.length) {
        d.search.path.forEach((node, i) => {
            if (i > 0) {
                const arrow = document.createElement("span");
                arrow.className = "path-arrow";
                arrow.textContent = "→";
                pathView.appendChild(arrow);
            }
            const el = document.createElement("span");
            el.className = "path-node";
            el.textContent = node;
            pathView.appendChild(el);
        });
    } else {
        pathView.innerHTML = '<span class="note">无证据路径（无据断言）</span>';
    }
    document.getElementById("pathMeta").textContent =
        `方法 ${d.search.method} · 扩展 ${d.search.expanded} 节点 · 关系约束 ` +
        (d.search.relation_path_ok ? "通过" : "不通过");

    // 证据列表
    const list = document.getElementById("evidenceList");
    list.innerHTML = "";
    d.retrieved_ids.forEach((id) => {
        const li = document.createElement("li");
        if (id === d.gold_answer || id === d.fact_id || id === d.gold_answer) { /* keep */ }
        li.className = id === d.gold_answer ? "gold" : "";
        li.innerHTML = `<span class="doc-id">${id}</span>`;
        list.appendChild(li);
    });

    // 流水线时间线
    const timeline = document.getElementById("stageTimeline");
    timeline.innerHTML = "";
    Object.entries(d.stages).forEach(([name, detail]) => {
        const li = document.createElement("li");
        li.innerHTML = `<div class="stage-name">${name}</div><div class="stage-detail">${detail}</div>`;
        timeline.appendChild(li);
    });

    // 校验信号
    setSignals("verifyView", d.verification, {
        semantic: "语义相似度", coverage: "事实覆盖率",
        relation: "关系一致性", hallucination_prob: "幻觉概率",
        verdict: "判定",
    });

    // 融合信号
    setSignals("fusionView", d.fusion, {
        belief_correct: "可信信任度", plausibility_correct: "可信似然度",
        belief_hallucinated: "幻觉信任度", conflict: "冲突系数",
    });
}

function setSignals(elId, obj, labels) {
    const box = document.getElementById(elId);
    box.innerHTML = "";
    if (!obj) { box.innerHTML = '<span class="note">未启用</span>'; return; }
    Object.entries(labels).forEach(([key, label]) => {
        const sig = document.createElement("div");
        sig.className = "signal";
        let val = obj[key];
        if (typeof val === "number" && key !== "conflict") {
            val = (val * 100).toFixed(1) + "%";
        }
        sig.innerHTML = `<span>${label}</span><b>${val ?? "—"}</b>`;
        box.appendChild(sig);
    });
}

askBtn.onclick = runQuery;
questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runQuery();
});
loadExamples();
