"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  dataset: null,
  head: null,        // {node, entity_id, name, type, degree}
  candidates: [],
  selected: null,
};

const SPLIT_COLOR = {
  train: "#6b7a8f",
  valid: "#d9a441",
  test: "#4fb477",
};
const PRED_COLOR = "#b07cc6";

function setStatus(text, isError) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("err", Boolean(isError));
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch (e) { /* giữ statusText */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

// ---------------------------------------------------------------- datasets

async function loadDatasets() {
  const body = await api("/api/datasets");
  const sel = $("dataset");
  sel.innerHTML = "";
  for (const d of body.datasets) {
    const opt = document.createElement("option");
    opt.value = d.name;
    opt.textContent = d.available ? d.name : `${d.name} (thiếu checkpoint)`;
    opt.disabled = !d.available;
    sel.appendChild(opt);
  }
  const first = body.datasets.find((d) => d.available);
  if (!first) {
    setStatus("không tìm thấy checkpoint nào trong fuselinker_moe/out/ckpts/", true);
    return;
  }
  sel.value = body.loaded && body.datasets.some((d) => d.name === body.loaded && d.available)
    ? body.loaded
    : first.name;
  await selectDataset(sel.value);
}

async function selectDataset(name) {
  state.dataset = name;
  state.head = null;
  state.candidates = [];
  state.selected = null;
  $("head-chosen").hidden = true;
  $("head-search").value = "";
  renderCandidates([]);
  $("path-box").hidden = true;
  setStatus(`đang nạp ${name}… (lần đầu mất 6–30 giây)`);
  try {
    // Tuần tự, không Promise.all: hai request song song vào lúc dataset chưa
    // nạp sẽ cùng kích hoạt một lần nạp checkpoint.
    const relations = await api(`/api/${name}/relations`);
    const examples = await api(`/api/${name}/examples`);
    const sel = $("relation");
    sel.innerHTML = "";
    for (const r of relations) {
      const opt = document.createElement("option");
      opt.value = String(r.index);
      opt.textContent = r.name;
      sel.appendChild(opt);
    }
    renderExamples(examples);
    setStatus(`${name}: ${relations.length} relation, model sẵn sàng`);
  } catch (err) {
    setStatus(`nạp ${name} hỏng: ${err.message}`, true);
  }
}

function renderExamples(examples) {
  const box = $("examples");
  box.innerHTML = "";
  if (!examples.length) {
    box.innerHTML = '<span class="empty">chưa có mẫu cho dataset này</span>';
    return;
  }
  for (const ex of examples) {
    const btn = document.createElement("button");
    btn.textContent = ex.label;
    btn.title = `${ex.head_name} — ${ex.relation_name}`;
    btn.addEventListener("click", async () => {
      setHead({ node: ex.head, entity_id: "", name: ex.head_name, type: "", degree: null });
      $("relation").value = String(ex.relation);
      document.querySelector(`input[name="side"][value="${ex.side}"]`).checked = true;
      await runPrediction();
    });
    box.appendChild(btn);
  }
}

// ------------------------------------------------------------ node search

let searchTimer = null;

$("head-search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  const q = e.target.value.trim();
  if (q.length < 2) {
    $("head-results").hidden = true;
    return;
  }
  searchTimer = setTimeout(() => searchNodes(q), 180);
});

async function searchNodes(q) {
  if (!state.dataset) return;
  try {
    const rows = await api(`/api/${state.dataset}/nodes?q=${encodeURIComponent(q)}&limit=20`);
    const ul = $("head-results");
    ul.innerHTML = "";
    if (!rows.length) {
      ul.innerHTML = '<li class="empty">không có node nào khớp</li>';
    }
    for (const row of rows) {
      const li = document.createElement("li");
      li.innerHTML = `${escapeHtml(row.name)}<span class="rid">${escapeHtml(row.entity_id)} · bậc ${row.degree}</span>`;
      li.addEventListener("click", () => {
        setHead(row);
        ul.hidden = true;
      });
      ul.appendChild(li);
    }
    ul.hidden = false;
  } catch (err) {
    setStatus(`tìm node hỏng: ${err.message}`, true);
  }
}

function setHead(row) {
  state.head = row;
  const box = $("head-chosen");
  const meta = [row.entity_id, row.type, row.degree === null ? null : `bậc ${row.degree}`]
    .filter(Boolean)
    .join(" · ");
  box.innerHTML = `<b>${escapeHtml(row.name)}</b>${meta ? `<span class="meta"> — ${escapeHtml(meta)}</span>` : ""}`;
  box.hidden = false;
  $("head-search").value = "";
  $("head-results").hidden = true;
}

// -------------------------------------------------------------- predicting

$("dataset").addEventListener("change", (e) => selectDataset(e.target.value));
$("run").addEventListener("click", runPrediction);

async function runPrediction() {
  if (!state.dataset) return;
  if (!state.head) {
    setStatus("chọn một node truy vấn trước", true);
    return;
  }
  const side = Number(document.querySelector('input[name="side"]:checked').value);
  const payload = {
    head: state.head.node,
    relation: Number($("relation").value),
    side: side,
    k: Number($("topk").value),
    hide_train: $("hide-train").checked,
    baselines: $("with-baselines").checked,
  };
  $("run").disabled = true;
  setStatus("đang chấm điểm…");
  try {
    const body = await api(`/api/${state.dataset}/predict`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.candidates = body.candidates;
    state.selected = null;
    renderQueryLine(body);
    renderCandidates(body.candidates);
    $("path-box").hidden = true;
    await drawGraph(body.query.head.node, body.candidates, side);
    setStatus(
      `${body.candidates.length} ứng viên · ${body.elapsed_ms} ms${body.cached ? " (từ cache)" : ""}`
    );
  } catch (err) {
    setStatus(`dự đoán hỏng: ${err.message}`, true);
  } finally {
    $("run").disabled = false;
  }
}

function renderQueryLine(body) {
  const q = body.query;
  const arrow = q.side === 1
    ? `<b>${escapeHtml(q.head.name)}</b> —[${escapeHtml(q.relation)}]→ <b>?</b>`
    : `<b>?</b> —[${escapeHtml(q.relation)}]→ <b>${escapeHtml(q.head.name)}</b>`;
  $("query-line").innerHTML = `${arrow} &nbsp;·&nbsp; ${escapeHtml(q.dataset)} · hỏi ${q.asks_for}`;
}

function renderCandidates(cands) {
  const tbody = document.querySelector("#candidates tbody");
  tbody.innerHTML = "";
  if (!cands.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty">chưa có kết quả. Chọn node và bấm Dự đoán.</td></tr>';
    renderBaselineNote([]);
    return;
  }
  cands.forEach((c, i) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="num">${c.rank}</td>
      <td>${escapeHtml(c.name)}<span class="rid">${escapeHtml(c.entity_id)}</span></td>
      <td>${escapeHtml(c.node_type)}</td>
      <td class="num">${c.score.toFixed(2)}</td>
      <td><span class="tag ${c.status}">${c.status}</span></td>
      ${baselineCell(c, "popularity")}
      ${baselineCell(c, "adamic_adar")}
      ${baselineCell(c, "ppr")}`;
    tr.addEventListener("click", () => selectCandidate(i, tr));
    tbody.appendChild(tr);
  });
  renderBaselineNote(cands);
}

const BASELINE_LABEL = { popularity: "Popularity", adamic_adar: "Adamic-Adar", ppr: "PPR" };

function renderBaselineNote(cands) {
  const box = $("baseline-note");
  const ranks = (cands[0] && cands[0].baseline_ranks) || {};
  const dead = Object.keys(ranks).filter((key) => ranks[key] === null);
  if (!dead.length) {
    box.hidden = true;
    return;
  }
  const names = dead.map((key) => BASELINE_LABEL[key] || key).join(" và ");
  box.textContent = `${names} không có tín hiệu cho truy vấn này: node truy vấn có bậc 0 trong đồ thị train, nên không xếp hạng được gì. Cột hiện "n/a" thay vì một thứ hạng.`;
  box.hidden = false;
}

function baselineCell(c, key) {
  const rank = c.baseline_ranks ? c.baseline_ranks[key] : undefined;
  if (rank === undefined) return '<td class="num">–</td>';
  if (rank === null) {
    // Baseline không có tín hiệu nào (node truy vấn bậc 0 trong train).
    return '<td class="num nosig" title="baseline này không có tín hiệu: node truy vấn bậc 0 trong đồ thị train">n/a</td>';
  }
  // Baseline xếp ứng viên này cao hơn model: đánh dấu, đừng giấu.
  const beat = rank < c.rank ? " beat" : "";
  const shown = Number.isInteger(rank) ? rank : rank.toFixed(1);
  return `<td class="num${beat}">${shown}</td>`;
}

async function selectCandidate(i, tr) {
  document.querySelectorAll("#candidates tbody tr").forEach((row) => row.classList.remove("sel"));
  tr.classList.add("sel");
  const cand = state.candidates[i];
  state.selected = cand;
  highlightInGraph(cand.node);
  await showPath(cand);
}

async function showPath(cand) {
  const box = $("path-box");
  const side = Number(document.querySelector('input[name="side"]:checked').value);
  const src = side === 1 ? state.head.node : cand.node;
  const dst = side === 1 ? cand.node : state.head.node;
  box.hidden = false;
  box.innerHTML = "đang tìm đường đi…";
  try {
    const body = await api(`/api/${state.dataset}/path?src=${src}&dst=${dst}&max_hops=3`);
    if (!body.path) {
      box.innerHTML = `<span class="hop">Không có đường đi ≤ 3 hop trong đồ thị train giữa
        <b>${escapeHtml(state.head.name)}</b> và <b>${escapeHtml(cand.name)}</b>.
        Dự đoán này không dựa trên một đường nối ngắn nào.</span>`;
      return;
    }
    if (!body.path.length) {
      box.innerHTML = '<span class="hop">Cùng một node.</span>';
      return;
    }
    const hops = body.path
      .map((e) => `<b>${escapeHtml(e.head_name)}</b> —[${escapeHtml(e.relation)}]→ <b>${escapeHtml(e.tail_name)}</b>`)
      .join(' <span class="hop">rồi</span> ');
    box.innerHTML = `<span class="hop">Đường đi ${body.path.length} hop trong train:</span><br>${hops}`;
  } catch (err) {
    box.innerHTML = `<span class="hop">tìm đường đi hỏng: ${escapeHtml(err.message)}</span>`;
  }
}

// ------------------------------------------------------------------- graph

let cy = null;

function ensureCy() {
  if (cy) return cy;
  cy = cytoscape({
    container: $("cy"),
    style: [
      {
        selector: "node",
        style: {
          "background-color": "#2b3542",
          "border-width": 1,
          "border-color": "#3c4756",
          label: "data(label)",
          color: "#cfd8e4",
          "font-size": 9,
          "text-valign": "center",
          "text-halign": "center",
          "text-wrap": "ellipsis",
          "text-max-width": 90,
          width: 26,
          height: 26,
        },
      },
      {
        selector: "node.head",
        style: { "background-color": "#5aa9e6", color: "#0a1017", width: 38, height: 38, "font-size": 10 },
      },
      { selector: "node.pred", style: { "background-color": PRED_COLOR, color: "#120a16" } },
      { selector: "node.hl", style: { "border-width": 3, "border-color": "#ffffff" } },
      {
        selector: "edge",
        style: {
          width: 1.5,
          "line-color": "data(color)",
          "target-arrow-color": "data(color)",
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.7,
          "curve-style": "bezier",
          label: "data(label)",
          "font-size": 8,
          color: "#8795a8",
          "text-rotation": "autorotate",
        },
      },
      { selector: "edge.pred", style: { "line-style": "dashed", width: 2 } },
    ],
  });
  cy.on("tap", "node", async (evt) => {
    // Lấy thẳng dữ liệu node đã gắn sẵn, không tra lại bằng tìm kiếm chuỗi:
    // tìm theo entity id là so khớp chứa, nên `"4959"` có thể ra `"14959"`.
    const payload = evt.target.data("payload");
    if (payload) setHead(payload);
    // Ứng viên cũ thuộc về truy vấn cũ. Vẽ lại chúng quanh node vừa bấm sẽ
    // dựng ra những cạnh "model dự đoán" mà model chưa hề được hỏi.
    state.candidates = [];
    state.selected = null;
    renderCandidates([]);
    $("query-line").textContent = "";
    $("path-box").hidden = true;
    setStatus(`đã chọn ${payload ? payload.name : "node"} — bấm Dự đoán để chạy model`);
    try {
      await drawGraph(Number(evt.target.id()), [], Number(document.querySelector('input[name="side"]:checked').value));
    } catch (err) {
      setStatus(`vẽ đồ thị hỏng: ${err.message}`, true);
    }
  });
  return cy;
}

async function drawGraph(headNode, candidates, side) {
  const graph = ensureCy();
  let hood;
  try {
    hood = await api(`/api/${state.dataset}/neighborhood?node=${headNode}&limit=60`);
  } catch (err) {
    setStatus(`vẽ đồ thị hỏng: ${err.message}`, true);
    return;
  }

  const elements = [];
  const added = new Set();
  // `payload` giữ nguyên bản ghi node của API, để lúc bấm vào node không phải
  // tra ngược bằng tìm kiếm chuỗi.
  const addNode = (node, payload, cls) => {
    if (added.has(node)) return;
    added.add(node);
    elements.push({
      data: { id: String(node), label: payload.name, entity_id: payload.entity_id, payload },
      classes: cls,
    });
  };

  for (const n of hood.nodes) {
    addNode(n.node, n, n.node === headNode ? "head" : "");
  }
  for (const e of hood.edges) {
    elements.push({
      data: {
        id: `e${e.h}-${e.relation_index}-${e.t}`,
        source: String(e.h),
        target: String(e.t),
        label: e.relation,
        color: SPLIT_COLOR[e.split] || SPLIT_COLOR.train,
      },
    });
  }

  // Ứng viên model đề xuất: nét đứt, màu riêng.
  for (const c of (candidates || []).slice(0, 12)) {
    addNode(
      c.node,
      { name: c.name, entity_id: c.entity_id, node: c.node, type: c.node_type, degree: null },
      "pred"
    );
    const source = side === 1 ? headNode : c.node;
    const target = side === 1 ? c.node : headNode;
    elements.push({
      data: {
        id: `p${source}-${target}`,
        source: String(source),
        target: String(target),
        label: `#${c.rank}`,
        color: PRED_COLOR,
      },
      classes: "pred",
    });
  }

  graph.elements().remove();
  graph.add(elements);
  graph.layout({ name: "cose", animate: false, nodeRepulsion: 9000, idealEdgeLength: 90, padding: 20 }).run();
  graph.fit(undefined, 24);
}

function highlightInGraph(node) {
  if (!cy) return;
  cy.nodes().removeClass("hl");
  const el = cy.getElementById(String(node));
  if (el) el.addClass("hl");
}

// -------------------------------------------------------------------- misc

function escapeHtml(s) {
  return String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

document.addEventListener("click", (e) => {
  if (!$("head-search").contains(e.target) && !$("head-results").contains(e.target)) {
    $("head-results").hidden = true;
  }
});

renderCandidates([]);
loadDatasets().catch((err) => setStatus(`khởi động hỏng: ${err.message}`, true));
