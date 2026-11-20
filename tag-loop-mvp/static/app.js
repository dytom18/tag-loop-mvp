const app = {
  data: null,
  view: "home",
  currentKb: localStorage.getItem("tagloop.currentKb") || "默认知识库",
  queue: {
    items: [],
    page: 1,
    pages: 1,
    page_size: 30,
    total: 0,
    status: "pending",
    knowledge_base: "",
  },
  selectedId: null,
  selectedRecord: null,
  selectedLabel: null,
  analysis: null,
  comparison: null,
  documents: [],
  documentsFor: null,
  policyBatch: null,
  viewingCompletedBatch: false,
  policyTaskBatch: null,
  lastPolicyBatch: localStorage.getItem("tagloop.lastPolicyBatch") || "",
  polling: false,
  queueRequest: 0,
  documentRequest: null,
  promptVersionLoaded: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function percent(value, digits = 0) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function number(value) {
  return new Intl.NumberFormat("zh-CN").format(Number(value || 0));
}

function compact(value) {
  const total = Number(value || 0);
  if (total >= 10000) return `${(total / 10000).toFixed(1)}万`;
  return number(total);
}

function formatDate(value) {
  if (!value) return "—";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.valueOf())) return value;
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(parsed);
}

function toast(message, error = false) {
  const node = document.createElement("div");
  node.className = `toast${error ? " is-error" : ""}`;
  node.textContent = message;
  $("#toastStack").append(node);
  window.setTimeout(() => node.remove(), 4200);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    throw new Error(payload.error || `请求失败（${response.status}）`);
  }
  return payload;
}

function jsonRequest(path, payload = undefined, options = {}) {
  return api(path, {
    ...options,
    method: options.method || "POST",
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
}

function confirmAction(title, message, confirmLabel = "确认") {
  const dialog = $("#confirmDialog");
  $("#confirmTitle").textContent = title;
  $("#confirmMessage").textContent = message;
  $("#confirmAcceptButton").textContent = confirmLabel;
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener(
      "close",
      () => resolve(dialog.returnValue === "confirm"),
      { once: true },
    );
  });
}

function priorityBadge(level = "P2", score = 0, reviewed = false) {
  if (reviewed) return `<span class="priority-badge is-p2">已确认</span>`;
  const safe = ["P0", "P1", "P2"].includes(level) ? level : "P2";
  return `<span class="priority-badge is-${safe.toLowerCase()}">${safe} · ${percent(score)}</span>`;
}

function knowledgeBases() {
  const rows = app.data?.knowledge_bases || [];
  const domains = app.data?.engines?.neural?.domains || [];
  const names = new Set([
    "默认知识库",
    app.currentKb,
    ...rows.map((item) => item.knowledge_base),
    ...domains.map((item) => item.domain),
  ]);
  return [...names].filter(Boolean).sort((a, b) => a.localeCompare(b, "zh-CN"));
}

function kbStats(name = app.currentKb) {
  return (
    app.data?.knowledge_bases?.find(
      (item) => item.knowledge_base === name,
    ) || {
      knowledge_base: name,
      total_records: 0,
      review_total: 0,
      waiting: 0,
      reviewed: 0,
      labeled: 0,
    }
  );
}

function modelDomain(name = app.currentKb) {
  return (app.data?.engines?.neural?.domains || []).find(
    (item) => item.domain === name,
  );
}

function currentTrainingSamples(name = app.currentKb) {
  const stats = kbStats(name);
  return Number(stats.labeled || 0) + Number(stats.reviewed || 0);
}

function setCurrentKb(name, { persist = true } = {}) {
  const value = String(name || "").trim() || "默认知识库";
  app.currentKb = value;
  if (persist) localStorage.setItem("tagloop.currentKb", value);
  const input = $("#knowledgeInput");
  if (input && document.activeElement !== input) input.value = value;
  const modelSelect = $("#modelKbSelect");
  if (modelSelect) modelSelect.value = value;
  updateKbControls();
  renderContext();
  if (app.view === "model") {
    renderModelStats();
    loadDocuments();
  }
}

function updateKbControls() {
  const names = knowledgeBases();
  const datalist = $("#knowledgeBaseList");
  if (datalist) {
    datalist.innerHTML = names
      .map((item) => `<option value="${escapeHtml(item)}"></option>`)
      .join("");
  }

  const reviewFilter = $("#reviewKbFilter");
  if (reviewFilter) {
    const current = reviewFilter.value;
    reviewFilter.innerHTML = `
      <option value="">全部知识库</option>
      ${names
        .map(
          (item) =>
            `<option value="${escapeHtml(item)}">${escapeHtml(item)}</option>`,
        )
        .join("")}
    `;
    reviewFilter.value = names.includes(current) ? current : "";
  }

  const modelSelect = $("#modelKbSelect");
  if (modelSelect) {
    modelSelect.innerHTML = names
      .map(
        (item) =>
          `<option value="${escapeHtml(item)}">${escapeHtml(item)}</option>`,
      )
      .join("");
    modelSelect.value = names.includes(app.currentKb)
      ? app.currentKb
      : names[0];
  }

  const input = $("#knowledgeInput");
  if (input && document.activeElement !== input) input.value = app.currentKb;
}

function renderGlobal() {
  if (!app.data) return;
  renderReviewBadge();
  const engines = app.data.engines || {};
  const ready =
    Boolean(engines.jev?.running) &&
    Boolean(engines.bge?.running);
  const light = $("#serviceState .status-light");
  light.classList.toggle("is-ready", ready);
  light.classList.toggle(
    "is-error",
    !engines.jev?.available && !engines.lightweight?.available,
  );
  $("#serviceState span:last-child").textContent = ready
    ? "本地服务正常"
    : "部分服务待命";
  updateKbControls();
  renderTasks();
  renderServiceGrid();
}

function renderHome() {
  if (!app.data) return;
  const stats = app.data.stats || {};
  $("#homeWaiting").textContent = compact(stats.waiting || 0);
  $("#homeReviewed").textContent = compact(stats.reviewed || 0);
  $("#homeUrgent").textContent = compact(stats.prioritized_reviews || 0);
  $("#homeKbCount").textContent = number(knowledgeBases().length);
  $("#homeReviewedCount").textContent = compact(
    (app.data.knowledge_bases || []).reduce(
      (total, item) => total + Number(item.reviewed || 0),
      0,
    ),
  );
  $("#homeDocs").textContent = number(
    app.data.engines?.rag?.documents || 0,
  );
  renderContext();
  if (app.analysis) renderAnalysisResult();
}

function renderContext() {
  if (!app.data) return;
  const stats = kbStats();
  const domain = modelDomain();
  $("#contextKbName").textContent = app.currentKb;
  $("#contextModelBadge").textContent = domain ? "已有模型" : "尚未训练";
  $("#contextKbCopy").textContent = domain
    ? `这个知识库已使用 ${number(domain.samples_seen || 0)} 条样本建立独立判断模型，后续人工审核会继续更新它。`
    : "这个知识库还没有独立模型。可以先使用通用判断，审核几条样本后再更新模型。";
  $("#contextReviewed").textContent = compact(stats.reviewed || 0);
  $("#contextWaiting").textContent = compact(stats.waiting || 0);
  $("#contextSamples").textContent = compact(
    domain?.samples_seen ?? currentTrainingSamples(),
  );
}

function renderAnalysisResult() {
  const result = app.analysis;
  if (!result) return;
  const prediction = result.prediction || {};
  const record = result.record || {};
  const fusion = prediction.fusion || {};
  const rag = prediction.rag || {};
  const probabilities = Object.entries(prediction.probabilities || {}).sort(
    (a, b) => Number(b[1]) - Number(a[1]),
  );
  const probabilityMarkup = probabilities
    .map(
      ([label, value]) => `
        <div class="probability-item">
          <span>${escapeHtml(label)}</span>
          <div class="probability-track"><i style="width:${Math.max(0, Math.min(100, Number(value) * 100))}%"></i></div>
          <b>${percent(value, 1)}</b>
        </div>
      `,
    )
    .join("");
  const evidence = (prediction.evidence || [])
    .map(
      (item) => `
        <span class="evidence-pill">
          ${escapeHtml(item.name)} × ${number(item.count)}
          <small>${escapeHtml(item.suggested_label)}</small>
        </span>
      `,
    )
    .join("");
  const entities = (prediction.uie_entities || [])
    .map(
      (item) => `
        <span class="evidence-pill">
          ${escapeHtml(item.label)}
          <b>${escapeHtml(item.value)}</b>
          <small>${percent(item.confidence)}</small>
        </span>
      `,
    )
    .join("");
  const votes = (fusion.model_votes || [])
    .map(
      (item) => `
        <div class="vote-card">
          <span>${escapeHtml(item.engine)}</span>
          <strong>${escapeHtml(item.label)}</strong>
          <em>${percent(item.confidence)}${item.abstain ? " · 转人工" : ""}</em>
        </div>
      `,
    )
    .join("");
  const supportingItems = (rag.items || [])
    .slice(0, 4)
    .map(
      (item) => `
        <div class="similar-card">
          <p>${escapeHtml(item.text || "")}</p>
          <b>${item.kind === "case" ? "人工案例" : "制度依据"}</b>
          <small>向量排序 ${item.vector_rank || "—"} · 关键词排序 ${item.bm25_rank || "—"}</small>
        </div>
      `,
    )
    .join("");
  const reasons = (fusion.review_reasons || []).length
    ? fusion.review_reasons
        .map((item) => `<span class="evidence-pill">${escapeHtml(item)}</span>`)
        .join("")
    : `<span class="evidence-pill">没有额外的风险冲突</span>`;
  const panel = $("#analysisResult");
  panel.hidden = false;
  panel.innerHTML = `
    <div class="result-head">
      <div>
        <p class="section-number">本次判断结果</p>
        <h2>${escapeHtml(record.external_id || record.title || "未命名数据")}</h2>
      </div>
      <span class="engine-label">${escapeHtml(prediction.engine || "本地判断")} · ${number(prediction.elapsed_ms || 0)} ms</span>
    </div>
    <div class="result-hero">
      <div class="decision-card">
        <div>
          <span>机器建议级别</span>
          <strong>${escapeHtml(prediction.label || "—")}</strong>
          <small>${escapeHtml(fusion.recommended_action || "进入人工确认")}</small>
        </div>
        <div class="confidence-gauge" style="--value:${Math.max(0, Math.min(100, Number(prediction.confidence || 0) * 100))}%">
          <b>${percent(prediction.confidence)}</b>
        </div>
      </div>
      <div class="probability-surface">
        <h3>四个级别的概率</h3>
        ${probabilityMarkup || `<p class="empty-inline">当前引擎未返回概率分布。</p>`}
      </div>
    </div>
    <div class="result-grid">
      <section class="result-block">
        <h3>证据线索</h3>
        <div class="evidence-list">${evidence || `<span class="evidence-pill">未命中显式规则</span>`}</div>
      </section>
      <section class="result-block">
        <h3>敏感实体</h3>
        <div class="evidence-list">${entities || `<span class="empty-inline">没有抽取到明确敏感实体。</span>`}</div>
      </section>
      <section class="result-block">
        <h3>模型意见</h3>
        <div class="vote-list">${votes || `<span class="empty-inline">当前为单一模型判断。</span>`}</div>
      </section>
      <section class="result-block">
        <h3>为什么需要人工看一眼</h3>
        <div class="risk-note${["P2"].includes(fusion.priority_level) ? " is-safe" : ""}">
          ${priorityBadge(fusion.priority_level, fusion.review_priority)}
          <p>${escapeHtml((fusion.review_reasons || []).join("；") || "模型结论相对稳定，但仍保留人工确认。")}</p>
        </div>
        <div class="evidence-list">${reasons}</div>
      </section>
      <section class="result-block wide">
        <h3>参考依据</h3>
        <div class="similar-list">${supportingItems || `<p class="empty-inline">本次没有检索到可参考的制度或案例。</p>`}</div>
      </section>
    </div>
    <div class="result-actions">
      <p>规则版本 ${escapeHtml(prediction.prompt_version || "内置")} · 结果仍需人工确认或改判。</p>
      <button class="button primary" data-action="review-analysis" type="button">
        送入人工审核
        <svg aria-hidden="true"><use href="#icon-arrow"></use></svg>
      </button>
    </div>
  `;
}

async function loadState({ refreshDocuments = false } = {}) {
  app.data = await api("/api/state");
  if (!app.currentKb) app.currentKb = "默认知识库";
  renderGlobal();
  renderHome();
  if (app.view === "model") {
    await renderModel({ refreshDocuments });
  } else if (app.view === "rules") {
    renderRules();
  }
}

async function analyzeDocument() {
  const text = $("#documentText").value.trim();
  if (!text) {
    toast("请先粘贴需要分级的内容", true);
    $("#documentText").focus();
    return;
  }
  const button = $("#analyzeButton");
  const original = button.innerHTML;
  button.disabled = true;
  button.innerHTML = `<span>正在分析</span><span class="loading-line"></span>`;
  try {
    const payload = await jsonRequest("/api/documents/analyze", {
      title: $("#documentTitle").value.trim(),
      text,
      engine: $("#engineSelect").value,
      use_uie: $("#uieCheckbox").checked,
      knowledge_base:
        $("#knowledgeInput").value.trim() || "默认知识库",
    });
    app.currentKb =
      payload.result.record.knowledge_base || app.currentKb;
    localStorage.setItem("tagloop.currentKb", app.currentKb);
    app.analysis = payload.result;
    await loadState();
    renderAnalysisResult();
    $("#analysisResult").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
    toast(`已生成建议：${payload.result.prediction.label}`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = original;
  }
}

async function importCsv(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append(
    "knowledge_base",
    $("#knowledgeInput").value.trim() || "默认知识库",
  );
  try {
    const payload = await api("/api/import", {
      method: "POST",
      body: form,
    });
    await loadState();
    toast(
      `已导入 ${number(payload.result.training_rows)} 条训练数据和 ${number(payload.result.record_rows)} 条待审核数据`,
    );
  } catch (error) {
    toast(error.message, true);
  } finally {
    $("#csvInput").value = "";
  }
}

async function loadDemo() {
  const hasData = Number(app.data?.stats?.total_records || 0) > 0;
  if (hasData) {
    const confirmed = await confirmAction(
      "载入演示数据？",
      "这会清空当前实验数据、审核记录和本地基线模型。",
      "清空并载入",
    );
    if (!confirmed) return;
  }
  try {
    const payload = await jsonRequest("/api/demo/long-text", {
      confirmation: "RESET",
    });
    app.analysis = null;
    $("#analysisResult").hidden = true;
    await loadState();
    toast(
      `演示数据已载入：${number(payload.result.review_rows)} 条待审核`,
    );
  } catch (error) {
    toast(error.message, true);
  }
}

function renderReviewBadge() {
  const batch = app.view === "review" ? app.policyBatch : null;
  const pending = Math.max(0, batch ? batch.total - batch.reviewed : app.data?.stats?.waiting || 0);
  const badge = $("#navPending");
  badge.textContent = `${batch ? "本批待审" : "全部待审"} ${compact(pending)}`;
  badge.classList.toggle("is-clear", pending === 0);
}

function renderEnterpriseWorkflow() {
  renderReviewBadge();
  const batch = app.view === "review" ? app.policyBatch : null;
  const show = ["home", "model"].includes(app.view) || Boolean(batch);
  const complete = Boolean(batch && batch.reviewed === batch.total);
  const showSummary = complete && !app.viewingCompletedBatch;
  const workflow = $("#enterpriseWorkflow");
  workflow.hidden = !show;
  workflow.classList.toggle("is-complete", complete);
  $("#reviewHeading").hidden = showSummary;
  $("#reviewTools").hidden = showSummary;
  $("#reviewShell").hidden = showSummary;
  $("#reviewTitle").textContent = complete ? "已确认记录" : "人工审核";
  $("#reviewDescription").textContent = complete
    ? "可查看每条记录的最终级别、审核人和确认理由。"
    : "核对机器建议、制度依据和风险线索后，确认最终级别。";
  $("#reviewKbFilter").hidden = Boolean(batch);
  $("#reviewStatusFilter").hidden = complete;
  if (!show) return;

  const home = app.view === "home";
  const model = app.view === "model";
  const ready = model && app.documentsFor === app.currentKb && app.documents.length > 0;
  const loading = model && app.documentRequest?.knowledgeBase === app.currentKb;
  const running = batch && app.policyTaskBatch === batch.batch_id;
  const unfinished = batch && batch.suggested + batch.failed < batch.total;
  const stage = batch ? (complete ? 4 : running ? 2 : 3) : ready ? 2 : 1;

  $$("#enterpriseWorkflow .workflow-steps li").forEach((item, index) => {
    item.classList.toggle("is-done", index + 1 < stage);
    if (index + 1 === stage) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
  $("#workflowStart").hidden = !home;
  $("#workflowActions").hidden = home;
  $("#workflowResume").hidden = !app.lastPolicyBatch;
  if (home && document.activeElement !== $("#workflowKb")) $("#workflowKb").value = app.currentKb;
  $("#workflowTemplate").hidden = !ready;
  $("#batchExportLink").hidden = !batch || Boolean(complete);
  $("#batchRetryButton").hidden = !batch || Boolean(complete || running) || !batch.failed;
  $("#workflowReviewed").hidden = !complete;
  $("#workflowReviewed").textContent = app.viewingCompletedBatch ? "返回导出" : "查看已确认记录";
  $("#workflowAllPending").hidden = !complete;
  const progress = $("#workflowProgress");
  progress.hidden = !batch || complete;
  if (batch) {
    progress.max = batch.total;
    progress.value = batch.reviewed;
  }

  let title = "第一步，选择知识库";
  let status = "每个批次都使用所选知识库的制度。";
  let action = "";
  if (model) {
    title = ready ? "第二步，上传待分级 CSV" : "第一步，准备制度";
    status = loading ? `${app.currentKb} · 正在读取制度` :
      ready ? `${app.currentKb} · ${app.documents.length} 份制度可用` :
      `${app.currentKb} · 添加制度并建立索引后，即可上传清单。`;
    action = loading ? "正在读取制度" : ready ? "上传待分级 CSV" : "添加制度";
  }
  if (batch) {
    title = complete ? "全部审核完成，可以导出" : running ? "第二步，正在生成建议" : "第三步，核对并确认分级";
    status = `${batch.knowledge_base} · 批次 ${batch.batch_id.slice(0, 8)} · 已生成 ${batch.suggested}/${batch.total} · 已确认 ${batch.reviewed}/${batch.total}`;
    if (complete) {
      status = `${batch.knowledge_base} · 批次 ${batch.batch_id.slice(0, 8)} · 已确认 ${batch.total} 条，可按资产 ID 回填台账。`;
    }
    if (batch.failed) status += ` · ${batch.failed} 条待重试或手工定级`;
    action = complete ? "导出最终结果" : running ? "正在生成建议" :
      unfinished && !batch.reviewed ? "继续生成建议" : "查看待确认记录";
  }

  $("#workflowNext").textContent = title;
  $("#workflowStatus").textContent = status;
  const button = $("#workflowAction");
  button.textContent = action;
  button.disabled = Boolean(loading || running || app.policyImporting);
}

async function advanceEnterpriseWorkflow() {
  if (app.view === "model") {
    if (app.documentsFor === app.currentKb && app.documents.length) {
      $("#policyCsvInput").click();
    } else {
      const form = $("#documentForm");
      form.hidden = false;
      $("#documentFormTitle").focus();
      form.scrollIntoView({ block: "center" });
    }
    return;
  }

  const batch = app.policyBatch;
  if (!batch) return;
  if (batch.reviewed === batch.total) {
    $("#batchExportLink").click();
  } else if (batch.suggested + batch.failed < batch.total && !batch.reviewed) {
    await retryPolicyBatch();
  } else {
    $("#reviewStatusFilter").value = "pending";
    $("#reviewSearch").value = "";
    await refreshBatchQueue();
    $("#queueList").scrollIntoView({ block: "start" });
  }
}

async function loadPolicyBatches(selected = $("#reviewBatchFilter").value) {
  const { batches } = await api("/api/batches");
  const filter = $("#reviewBatchFilter");
  filter.innerHTML = '<option value="">全部批次</option>' + batches.map((batch) =>
    `<option value="${escapeHtml(batch.batch_id)}">${escapeHtml(batch.knowledge_base)} · ${escapeHtml(batch.batch_id.slice(0, 8))} · 已确认 ${batch.reviewed}/${batch.total}${batch.failed ? ` · 失败 ${batch.failed}` : ""}</option>`
  ).join("");
  filter.value = batches.some((batch) => batch.batch_id === selected) ? selected : "";
  const batch = batches.find((item) => item.batch_id === filter.value);
  const link = $("#batchExportLink");
  if ((batch?.batch_id || null) !== (app.policyBatch?.batch_id || null)) {
    app.viewingCompletedBatch = false;
  }
  app.policyBatch = batch || null;
  if (batch) {
    app.lastPolicyBatch = batch.batch_id;
    localStorage.setItem("tagloop.lastPolicyBatch", batch.batch_id);
    link.href = `/api/batches/${batch.batch_id}/export.csv`;
  } else {
    link.removeAttribute("href");
  }
  renderEnterpriseWorkflow();
}

async function showCompletedBatchRecords() {
  const batch = app.policyBatch;
  if (!batch || batch.reviewed !== batch.total) return;
  app.viewingCompletedBatch = !app.viewingCompletedBatch;
  renderEnterpriseWorkflow();
  if (app.viewingCompletedBatch) {
    $("#reviewStatusFilter").value = "reviewed";
    $("#reviewSearch").value = "";
    await refreshBatchQueue();
  } else {
    $("#workflowNext").focus();
  }
}

async function refreshBatchQueue() {
  app.queue.page = 1;
  app.selectedId = null;
  app.selectedRecord = null;
  await loadQueue({ selectFirst: true });
}

async function importPolicyCsv(file) {
  if (!file) return;
  app.policyImporting = true;
  renderEnterpriseWorkflow();
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("knowledge_base", app.currentKb);
    const payload = await api("/api/batches", { method: "POST", body: form });
    app.policyTaskBatch = payload.task ? payload.batch_id : null;
    toast(payload.task
      ? `已提交 ${payload.total} 条资产，后台正在处理`
      : "已打开已有批次，审核进度已保留");
    $("#reviewKbFilter").value = "";
    $("#reviewStatusFilter").value = "pending";
    $("#reviewSearch").value = "";
    app.queue.page = 1;
    app.selectedId = null;
    app.selectedRecord = null;
    await setView("review", { batchId: payload.batch_id });
    if (payload.task) {
      const task = await waitForTask(payload.task);
      app.policyTaskBatch = null;
      toast(`已生成 ${task.result.suggested} 条建议，${task.result.failed} 条待重试`);
      await loadPolicyBatches();
      if (app.view === "review" && $("#reviewBatchFilter").value === payload.batch_id) {
        await loadQueue();
        if (app.selectedId && !app.selectedRecord?.machine_label &&
            !$("#reviewNote")?.value.trim() && !app.selectedLabel) {
          await selectRecord(app.selectedId);
        }
      }
    }
  } catch (error) {
    toast(error.message, true);
  } finally {
    app.policyImporting = false;
    app.policyTaskBatch = null;
    $("#policyCsvInput").value = "";
    renderEnterpriseWorkflow();
  }
}

async function retryPolicyBatch() {
  const batchId = $("#reviewBatchFilter").value;
  if (!batchId) return;
  const button = $("#batchRetryButton");
  button.disabled = true;
  try {
    const { task } = await jsonRequest(`/api/batches/${encodeURIComponent(batchId)}/retry`, {});
    if (task) {
      app.policyTaskBatch = batchId;
      renderEnterpriseWorkflow();
      const completed = await waitForTask(task);
      app.policyTaskBatch = null;
      toast(`已生成 ${completed.result.suggested} 条建议，${completed.result.failed} 条待重试`);
    } else {
      toast("这个批次没有待生成的建议");
    }
    await loadPolicyBatches();
    if (app.view === "review") await loadQueue();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    app.policyTaskBatch = null;
    renderEnterpriseWorkflow();
  }
}

function queueQuery() {
  const params = new URLSearchParams({
    page: String(app.queue.page),
    page_size: String(app.queue.page_size),
    status: $("#reviewStatusFilter").value,
    knowledge_base: $("#reviewKbFilter").value,
    q: $("#reviewSearch").value.trim(),
    batch_id: $("#reviewBatchFilter").value,
  });
  return params.toString();
}

async function loadQueue({ selectFirst = false } = {}) {
  const requestId = ++app.queueRequest;
  const batchAtStart = app.policyBatch;
  if (batchAtStart && batchAtStart.reviewed === batchAtStart.total && !app.viewingCompletedBatch) {
    return;
  }
  try {
    const payload = await api(`/api/records?${queueQuery()}`);
    if (requestId !== app.queueRequest) return;
    app.queue = payload;
    const batch = app.policyBatch;
    const kb = $("#reviewKbFilter").value;
    const scope = kbStats(kb);
    const stats = app.data?.stats || {};
    $("#reviewWaitingCount").textContent = compact(
      batch ? batch.total - batch.reviewed : kb ? scope.waiting : stats.waiting,
    );
    $("#reviewScopeText").textContent = batch
      ? `${batch.reviewed} / ${batch.total} 已确认`
      : kb ? `${scope.reviewed} / ${scope.review_total} 已确认`
        : `${stats.reviewed || 0} / ${stats.review_total || 0} 已确认`;
    renderQueue();
    if (selectFirst || !app.selectedId) {
      if (payload.items[0]) {
        await selectRecord(payload.items[0].id);
      } else {
        app.selectedId = null;
        app.selectedRecord = null;
        renderReviewDetail();
      }
    } else if (!payload.items.some((item) => item.id === app.selectedId)) {
      await selectRecord(app.selectedId);
    } else {
      renderQueue();
    }
  } catch (error) {
    toast(error.message, true);
  }
}

function renderQueue() {
  const queue = app.queue;
  $("#queueSummary").textContent = `${number(queue.total)} 条`;
  const list = $("#queueList");
  if (!queue.items.length) {
    list.innerHTML = `<div class="empty-state" style="min-height:280px"><h2>没有符合条件的记录</h2><p>调整筛选条件，或先在工作台提交一批数据。</p></div>`;
    $("#queuePagination").innerHTML = "";
    return;
  }
  list.innerHTML = queue.items
    .map(
      (item) => `
        <button class="queue-item${item.id === app.selectedId ? " is-active" : ""}" data-record-id="${item.id}" type="button">
          <strong>${escapeHtml(item.external_id || `记录 #${item.id}`)}</strong>
          <p>${escapeHtml((item.text || "").slice(0, 150))}</p>
          <span class="queue-item-meta">
            <span>${escapeHtml(item.final_label || item.machine_label || "—")} · ${escapeHtml(item.knowledge_base || "默认知识库")}</span>
            ${priorityBadge(item.priority_level, item.review_priority, item.reviewed)}
          </span>
        </button>
      `,
    )
    .join("");
  $("#queuePagination").innerHTML = `
    <button type="button" data-queue-page="${queue.page - 1}" ${queue.page <= 1 ? "disabled" : ""}>← 上一页</button>
    <span>${queue.page} / ${queue.pages}</span>
    <button type="button" data-queue-page="${queue.page + 1}" ${queue.page >= queue.pages ? "disabled" : ""}>下一页 →</button>
  `;
}

async function selectRecord(recordId, { rerenderQueue = true } = {}) {
  if (!recordId) {
    app.selectedId = null;
    app.selectedRecord = null;
    renderReviewDetail();
    return;
  }
  try {
    const payload = await api(`/api/records/${recordId}`);
    app.selectedId = recordId;
    app.selectedRecord = payload.record;
    app.selectedLabel =
      payload.record.human_label || payload.record.machine_label || null;
    if (rerenderQueue) renderQueue();
    renderReviewDetail();
  } catch (error) {
    toast(error.message, true);
  }
}

function renderReviewDetail() {
  const container = $("#reviewDetail");
  const record = app.selectedRecord;
  if (!record) {
    container.innerHTML = `
      <div class="empty-state">
        <span class="empty-mark"><svg aria-hidden="true"><use href="#icon-review"></use></svg></span>
        <h2>从队列选择一条记录</h2>
        <p>审核结论会更新当前知识库，并保留操作理由。</p>
      </div>
    `;
    return;
  }
  const labels = app.data?.labels || [];
  const evidence = (record.evidence || [])
    .map(
      (item) =>
        `<span class="evidence-pill">${escapeHtml(item.name)} × ${number(item.count)}</span>`,
    )
    .join("");
  const entities = (record.entities || [])
    .map(
      (item) =>
        `<span class="evidence-pill">${escapeHtml(item.label)} <b>${escapeHtml(item.value)}</b> <small>${percent(item.confidence)}</small></span>`,
    )
    .join("");
  const reasons = (record.review_reasons || []).join("；");
  const policies = (record.fusion?.rag?.items || []).filter((item) => item.kind === "policy");
  const previousIndex = app.queue.items.findIndex(
    (item) => item.id === record.id,
  );
  container.innerHTML = `
    <div class="record-head">
      <div>
        <p class="section-number">记录 #${record.id}</p>
        <h2 tabindex="-1">${escapeHtml(record.external_id || "未命名数据")}</h2>
        <p class="record-meta">${escapeHtml(record.knowledge_base || "默认知识库")} · ${escapeHtml(record.source || "本地导入")} · ${number((record.text || "").length)} 字符</p>
      </div>
      <div class="record-badges">
        ${priorityBadge(record.priority_level, record.review_priority, record.reviewed)}
        <span class="state-pill">${record.reviewed ? "人工已确认" : "等待确认"}</span>
      </div>
    </div>
    <div class="record-nav">
      <span>${previousIndex >= 0 ? `当前页第 ${previousIndex + 1} / ${app.queue.items.length} 条` : "当前记录不在筛选页中"}</span>
      <div>
        <button type="button" data-record-nav="previous">上一条</button>
        <button type="button" data-record-nav="next">${record.reviewed ? "下一条" : "下一待审核"}</button>
      </div>
    </div>
    <div class="record-text">${escapeHtml(record.text || "")}</div>
    <div class="machine-summary">
      <div>
        <span>机器建议 · ${escapeHtml(record.engine || "本地判断")}</span>
        <strong>${escapeHtml(record.machine_label || "—")}</strong>
        <small>规则版本 ${escapeHtml(record.prompt_version || "内置")}</small>
      </div>
      <b>${percent(record.confidence, 1)}</b>
    </div>
    ${record.batch_id ? `
      <section class="review-section">
        <h3>企业制度检索参考</h3>
        ${policies.map((item) => `
          <p><strong>${escapeHtml(item.metadata?.title || "制度片段")} · ${escapeHtml(item.metadata?.version || "")}</strong><br>${escapeHtml(item.text)}</p>
        `).join("") || "<p>暂无制度片段，请人工查核适用条款。</p>"}
        ${record.analysis_error ? `<p>${escapeHtml(record.analysis_error)}</p>` : ""}
      </section>` : ""}
    <div class="review-signal${["P2"].includes(record.priority_level) ? " is-safe" : ""}">
      ${priorityBadge(record.priority_level, record.review_priority)}
      <div>
        <strong>${escapeHtml(record.fusion?.recommended_action || "常规人工复核")}</strong>
        <p>${escapeHtml(reasons || "当前没有明显冲突，请根据业务规则确认。")}</p>
      </div>
    </div>
    <section class="review-section">
      <h3>证据与敏感实体</h3>
      <div class="evidence-list">${evidence || `<span class="empty-inline">没有显式规则线索。</span>`}</div>
      <div class="evidence-list" style="margin-top:8px">${entities || `<span class="empty-inline">尚未抽取实体，可手动运行。</span>`}</div>
    </section>
    ${record.reviewed && record.batch_id ? `
      <section class="review-section final-review" aria-label="人工确认结果">
        <h3>最终级别 · ${escapeHtml(record.human_label)}</h3>
        <p>审核人 ${escapeHtml(record.reviewer || "—")} · ${escapeHtml(formatDate(record.reviewed_at))}</p>
        <p>${escapeHtml(record.review_note || "采纳机器建议，未填写额外说明。")}</p>
      </section>` : `
    <div class="label-heading">
      <strong>人工确认数据级别</strong>
      <span>快捷键 1–${labels.length}，回车保存</span>
    </div>
    <div class="review-label-grid">
      ${labels
        .map(
          (label, index) => `
            <button class="label-button${label === app.selectedLabel ? " is-selected" : ""}" data-select-label="${escapeHtml(label)}" type="button">
              <small>${index + 1}</small>
              <span>${escapeHtml(label)}</span>
            </button>
          `,
        )
        .join("")}
    </div>
    ${record.batch_id ? `<label>审核人 <input id="reviewerInput" maxlength="100" required value="${escapeHtml(record.reviewer || localStorage.getItem("tagloop.reviewer") || "")}" ${record.reviewed ? "disabled" : ""}></label>` : ""}
    ${record.batch_id ? '<label for="reviewNote" class="review-note-label">审核说明 <small>改判或手工定级时必填</small></label>' : ""}
    <textarea class="review-note" id="reviewNote" maxlength="1000" placeholder="填写改判原因，例如：仅含内部汇总指标，不包含个人信息。" ${record.reviewed ? "disabled" : ""}>${escapeHtml(record.review_note || "")}</textarea>
    <div class="review-actions">
      <button class="button outline" id="extractEntitiesButton" type="button">重新抽取实体</button>
      <button class="button outline" id="reanalyzeButton" type="button" ${record.reviewed ? "disabled" : ""}>重新计算本篇</button>
      <button class="button primary" id="saveReviewButton" type="button" ${record.reviewed ? "disabled" : ""}>${record.reviewed ? "本篇已确认" : "确认并保存"}</button>
    </div>`}
    <section class="review-section">
      <h3>相似人工案例</h3>
      <div class="similar-list" id="similarCases"><span class="empty-inline">正在检索…</span></div>
    </section>
  `;
  loadSimilarCases(record.id);
}

async function loadSimilarCases(recordId) {
  try {
    const payload = await api(`/api/records/${recordId}/similar?limit=4`);
    const container = $("#similarCases");
    if (!container || app.selectedId !== recordId) return;
    const cases = payload.cases || [];
    container.innerHTML = cases.length
      ? cases
          .map(
            (item) => `
              <div class="similar-card">
                <p>${escapeHtml(item.text || "")}</p>
                <b>${escapeHtml(item.label || "—")}</b>
                <small>向量 ${item.vector_rank || "—"} · 关键词 ${item.bm25_rank || "—"}</small>
              </div>
            `,
          )
          .join("")
      : `<span class="empty-inline">还没有足够相似的人工案例。</span>`;
  } catch (error) {
    const container = $("#similarCases");
    if (container) {
      container.innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    }
  }
}

async function saveReview() {
  const record = app.selectedRecord;
  if (!record || record.reviewed || !app.selectedLabel || app.reviewSaving) {
    toast("请先选择一个数据级别", true);
    return;
  }
  const reviewer = $("#reviewerInput")?.value.trim() || "";
  const note = $("#reviewNote")?.value.trim() || "";
  if (record.batch_id && (!reviewer || (app.selectedLabel !== record.machine_label && !note))) {
    toast(!reviewer ? "请填写审核人" : "改判或手工定级时请填写理由", true);
    return;
  }
  const button = $("#saveReviewButton");
  app.reviewSaving = true;
  button.disabled = true;
  button.textContent = "保存中…";
  try {
    const payload = await jsonRequest(
      `/api/records/${record.id}/review`,
      {
        label: app.selectedLabel,
        note,
        reviewer,
      },
    );
    if (reviewer) localStorage.setItem("tagloop.reviewer", reviewer);
    if (!record.batch_id) toast(`已保存 ${payload.result.label}`);
    app.selectedId = null;
    app.selectedRecord = null;
    app.data = payload.state;
    renderGlobal();
    renderHome();
    if (record.batch_id) {
      await loadPolicyBatches();
      const batch = app.policyBatch;
      if (app.view === "review" && batch?.batch_id === record.batch_id && batch.reviewed === batch.total) {
        $("#workflowNext").focus({ preventScroll: true });
        window.scrollTo({ top: 0, behavior: "instant" });
        return;
      }
    }
    await loadQueue({ selectFirst: true });
    if (record.batch_id && app.view === "review") {
      $("#reviewDetail .record-head h2")?.focus();
    }
  } catch (error) {
    toast(error.message, true);
  } finally {
    app.reviewSaving = false;
    if (button.isConnected) {
      button.disabled = false;
      button.textContent = "确认并保存";
    }
  }
}

async function extractEntities() {
  const record = app.selectedRecord;
  if (!record) return;
  const button = $("#extractEntitiesButton");
  button.disabled = true;
  button.textContent = "正在抽取…";
  try {
    const payload = await api(`/api/records/${record.id}/entities`, {
      method: "POST",
    });
    const detail = await api(`/api/records/${record.id}`);
    app.selectedRecord = detail.record;
    renderReviewDetail();
    toast(
      payload.result.engine === "rule-fallback"
        ? "实体模型暂不可用，已使用规则抽取"
        : `已抽取 ${payload.result.entities.length} 个敏感实体`,
    );
  } catch (error) {
    toast(error.message, true);
  }
}

async function reanalyzeRecord() {
  const record = app.selectedRecord;
  if (!record) return;
  const button = $("#reanalyzeButton");
  button.disabled = true;
  button.textContent = "正在重算…";
  try {
    const payload = await jsonRequest(
      `/api/records/${record.id}/reanalyze`,
      { engine: "fusion", use_uie: false },
    );
    const detail = await api(`/api/records/${record.id}`);
    app.selectedRecord = detail.record;
    app.selectedLabel =
      detail.record.human_label || detail.record.machine_label;
    await loadState();
    renderReviewDetail();
    toast(`已重新计算：${payload.result.prediction.label}`);
  } catch (error) {
    toast(error.message, true);
  }
}

async function moveRecord(direction) {
  const items = app.queue.items;
  const index = items.findIndex((item) => item.id === app.selectedId);
  if (direction === "previous" && index > 0) {
    await selectRecord(items[index - 1].id);
    return;
  }
  if (direction === "previous" && app.queue.page > 1) {
    app.queue.page -= 1;
    const payload = await api(`/api/records?${queueQuery()}`);
    app.queue = payload;
    renderQueue();
    await selectRecord(payload.items[payload.items.length - 1]?.id);
    return;
  }
  if (direction === "previous") return;
  const includeReviewed = $("#reviewStatusFilter").value === "reviewed";
  const canSelect = (item) => includeReviewed || !item.reviewed;
  const nextInPage = items.slice(Math.max(0, index + 1)).find(canSelect);
  if (nextInPage) {
    await selectRecord(nextInPage.id);
    return;
  }
  if (app.queue.page < app.queue.pages) {
    app.queue.page += 1;
    const payload = await api(`/api/records?${queueQuery()}`);
    app.queue = payload;
    renderQueue();
    await selectRecord(
      payload.items.find(canSelect)?.id ||
        payload.items[0]?.id,
    );
  }
}

async function openReview(recordId = null) {
  await loadQueue({ selectFirst: !recordId });
  if (recordId) await selectRecord(recordId);
}

function renderModelStats() {
  const stats = kbStats();
  const domain = modelDomain();
  const samples = currentTrainingSamples();
  $("#modelKbTitle").textContent = app.currentKb;
  $("#modelKbSelect").value = app.currentKb;
  $("#modelReadyText").textContent = domain
    ? "已有独立模型"
    : "尚未建立模型";
  $("#modelReadyHint").textContent = domain
    ? `已学习 ${number(domain.samples_seen || 0)} 条样本`
    : samples >= 4
      ? "已具备首次训练条件"
      : "至少需要 4 条样本和 2 个标签";
  $("#modelSamples").textContent = compact(samples);
  $("#modelWaiting").textContent = compact(stats.waiting || 0);
  const trainButton = $("#trainModelButton");
  trainButton.disabled = samples < 4;
  trainButton.title =
    samples < 4 ? "至少需要 4 条人工确认或带标签样本" : "";
  $("#documentHeading").textContent =
    `「${app.currentKb}」的制度文档`;
}

function renderModel({ refreshDocuments = false } = {}) {
  if (!app.data) return;
  updateKbControls();
  renderModelStats();
  renderTasks();
  return loadDocuments({ refresh: refreshDocuments });
}

function taskStatusLabel(status) {
  return (
    {
      queued: "排队中",
      running: "处理中",
      completed: "已完成",
      failed: "失败",
    }[status] || status
  );
}

function renderTasks() {
  const tasks = app.data?.tasks || [];
  const list = $("#taskList");
  if (!list) return;
  $("#taskCountBadge").textContent = `${tasks.length} 个`;
  if (!tasks.length) {
    list.innerHTML = `<span class="empty-inline">暂无后台任务。训练和索引重建会在后台执行。</span>`;
    return;
  }
  list.innerHTML = tasks
    .map(
      (task) => `
        <div class="task-card">
          <div class="task-card-head">
            <strong>${escapeHtml(task.label)}</strong>
            <span class="task-status is-${task.status}">${taskStatusLabel(task.status)}</span>
          </div>
          <div class="task-progress"><i style="width:${Math.max(0, Math.min(100, Number(task.progress || 0)))}%"></i></div>
          <p>${task.error ? escapeHtml(task.error) : formatDate(task.finished_at || task.started_at || task.created_at)}</p>
        </div>
      `,
    )
    .join("");
}

async function refreshTasks() {
  const payload = await api("/api/tasks?limit=12");
  app.data.tasks = payload.tasks;
  renderTasks();
  return payload.tasks;
}

async function waitForTask(task) {
  let current = task;
  while (["queued", "running"].includes(current.status)) {
    await new Promise((resolve) => setTimeout(resolve, 900));
    const payload = await api(`/api/tasks/${current.id}`);
    current = payload.task;
    app.data.tasks = [
      current,
      ...(app.data.tasks || []).filter((item) => item.id !== current.id),
    ].slice(0, 12);
    renderTasks();
  }
  if (current.status === "failed") {
    throw new Error(current.error || "后台任务失败");
  }
  return current;
}

async function enqueueTask(path, payload, button, busyText) {
  const original = button.textContent;
  button.disabled = true;
  button.textContent = busyText;
  try {
    const response = await jsonRequest(path, payload || {});
    app.data.tasks = [
      response.task,
      ...(app.data.tasks || []).filter(
        (item) => item.id !== response.task.id,
      ),
    ];
    renderTasks();
    toast("任务已进入后台队列");
    const completed = await waitForTask(response.task);
    await loadState();
    return completed;
  } finally {
    if (button.isConnected) {
      button.disabled = false;
      button.textContent = original;
    }
  }
}

async function trainModel() {
  if (currentTrainingSamples() < 4) {
    toast("至少需要 4 条人工确认或带标签样本", true);
    return;
  }
  try {
    await enqueueTask(
      "/api/tasks/train-adapter",
      { knowledge_base: app.currentKb },
      $("#trainModelButton"),
      "已进入学习队列",
    );
    renderModelStats();
    toast(`「${app.currentKb}」模型已更新`);
  } catch (error) {
    toast(error.message, true);
  }
}

async function rebuildIndexes() {
  try {
    await enqueueTask(
      "/api/tasks/reindex",
      {},
      $("#reindexButton"),
      "正在排队",
    );
    toast("语义与关键词索引已重建");
  } catch (error) {
    toast(error.message, true);
  }
}

async function trainBaseline() {
  try {
    await enqueueTask(
      "/api/tasks/train-baseline",
      {},
      $("#trainBaselineButton"),
      "正在排队",
    );
    toast("兼容基线已重新训练");
  } catch (error) {
    toast(error.message, true);
  }
}

function loadDocuments({ refresh = false } = {}) {
  const knowledgeBase = app.currentKb;
  if (!refresh && app.documentRequest?.knowledgeBase === knowledgeBase) {
    return app.documentRequest.promise;
  }
  const request = { knowledgeBase };
  app.documentRequest = request;
  app.documentsFor = null;
  app.documents = [];
  renderEnterpriseWorkflow();
  renderDocuments();
  request.promise = (async () => {
    try {
      const payload = await api(
        `/api/knowledge/documents?knowledge_base=${encodeURIComponent(knowledgeBase)}`,
      );
      if (app.documentRequest !== request || app.currentKb !== knowledgeBase) return;
      app.documents = payload.documents || [];
      app.documentsFor = knowledgeBase;
      renderDocuments();
    } catch (error) {
      if (app.documentRequest !== request || app.currentKb !== knowledgeBase) return;
      $("#documentList").innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    } finally {
      if (app.documentRequest === request) {
        app.documentRequest = null;
        renderEnterpriseWorkflow();
      }
    }
  })();
  return request.promise;
}

function renderDocuments() {
  const list = $("#documentList");
  if (!list) return;
  if (!app.documents.length) {
    list.innerHTML = `
      <div class="empty-state" style="min-height:220px">
        <h2>还没有制度文档</h2>
        <p>添加分类制度、字段说明或模板后，系统会自动建立混合检索索引。</p>
      </div>
    `;
    return;
  }
  list.innerHTML = app.documents
    .map(
      (document) => `
        <div class="document-row">
          <span class="document-icon"><svg aria-hidden="true"><use href="#icon-doc"></use></svg></span>
          <div>
            <strong>${escapeHtml(document.title)}</strong>
            <small>${escapeHtml(document.source || "本地制度")} · ${escapeHtml(document.version)} · ${formatDate(document.updated_at)}</small>
          </div>
          <button type="button" data-delete-document="${document.id}">删除</button>
        </div>
      `,
    )
    .join("");
}

async function saveDocument(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const content = $("#documentFormContent").value.trim();
  const title = $("#documentFormTitle").value.trim();
  if (!title || !content) {
    toast("请填写文档标题和规则正文", true);
    return;
  }
  const submit = form.querySelector(
    'button[type="submit"]',
  );
  submit.disabled = true;
  submit.textContent = "正在建立索引…";
  try {
    await jsonRequest("/api/knowledge/documents", {
      title,
      content,
      source: $("#documentFormSource").value.trim(),
      knowledge_base: app.currentKb,
      version: $("#documentFormVersion").value.trim() || "v1",
      suggested_label: $("#documentFormLabel").value || null,
    });
    form.reset();
    $("#documentFormVersion").value = "v1";
    form.hidden = true;
    await loadState({ refreshDocuments: true });
    toast("制度文档已保存并建立检索索引");
  } catch (error) {
    toast(error.message, true);
  } finally {
    if (submit.isConnected) {
      submit.disabled = false;
      submit.textContent = "保存并建立索引";
    }
  }
}

async function deleteDocument(documentId) {
  const document = app.documents.find((item) => item.id === documentId);
  const confirmed = await confirmAction(
    "删除制度文档？",
    `「${document?.title || "该文档"}」会同时从语义索引和关键词索引中删除。`,
    "删除",
  );
  if (!confirmed) return;
  try {
    await api(`/api/knowledge/documents/${documentId}`, {
      method: "DELETE",
    });
    await loadState({ refreshDocuments: true });
    toast("制度文档与检索索引已删除");
  } catch (error) {
    toast(error.message, true);
  }
}

function renderServiceGrid() {
  const grid = $("#serviceGrid");
  if (!grid || !app.data) return;
  const engines = app.data.engines || {};
  const rows = [
    ["快速判断", engines.jev?.running ? "在线" : "未启动", engines.jev?.device || "CPU"],
    ["敏感实体", engines.uie?.running ? "已加载" : engines.uie?.available ? "待首次调用" : "未安装", engines.uie?.model || "规则回退"],
    ["知识库模型", engines.neural?.running ? `${engines.neural.domains?.length || 0} 个知识库` : "未就绪", engines.bge?.model || engines.neural?.model || "—"],
    ["语义检索", engines.rag?.backend || "未就绪", engines.rag?.encoder_id || "—"],
    ["关键词检索", engines.rag?.bm25_backend || "未就绪", engines.rag?.bm25_tokenizer || "—"],
    ["判断规则", app.data.active_prompt?.version || "内置", `${app.data.prompts?.length || 0} 个版本`],
  ];
  grid.innerHTML = rows
    .map(
      ([name, status, detail]) => `
        <div class="service-card">
          <span>${escapeHtml(name)}</span>
          <strong>${escapeHtml(status)}</strong>
          <small>${escapeHtml(detail)}</small>
        </div>
      `,
    )
    .join("");
}

function signedPoints(value) {
  if (value === null || value === undefined) return "—";
  return `${Number(value) >= 0 ? "+" : ""}${(Number(value) * 100).toFixed(1)} 个百分点`;
}

function renderEvaluation() {
  const container = $("#evaluationContent");
  const result = app.comparison?.result;
  if (!result) {
    container.innerHTML = `
      <div class="empty-state" style="min-height:460px">
        <span class="empty-mark"><svg aria-hidden="true"><use href="#icon-chart"></use></svg></span>
        <h2>还没有评估结果</h2>
        <p>先完成一些人工审核，再计算人工反馈前后的变化。</p>
      </div>
    `;
    return;
  }
  const delta = Number(result.delta?.accuracy || 0);
  const conclusion =
    delta > 0
      ? `准确率提升了 ${signedPoints(delta)}。`
      : delta < 0
        ? `准确率变化 ${signedPoints(delta)}，需要检查新增标签是否污染了训练集。`
        : "本轮人工反馈没有改变固定验证集准确率。";
  const metrics = [
    ["准确率", result.before.accuracy, result.after.accuracy, result.delta.accuracy],
    ["Macro F1", result.before.macro_f1, result.after.macro_f1, result.delta.macro_f1],
    ["高风险召回", result.before.high_risk_recall, result.after.high_risk_recall, result.delta.high_risk_recall],
    ["核心级召回", result.before.core_recall, result.after.core_recall, result.delta.core_recall],
  ]
    .map(
      ([label, before, after, change]) => `
        <article class="metric-card">
          <span>${escapeHtml(label)}</span>
          <strong>${percent(after, 1)}</strong>
          <small>修正前 ${percent(before, 1)} · ${signedPoints(change)}</small>
        </article>
      `,
    )
    .join("");
  const evaluationRows = result.evaluation_rows || [];
  const rows = evaluationRows
    .slice(0, 20)
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml((row.text || "").slice(0, 180))}</td>
          <td>${escapeHtml(row.truth)}</td>
          <td class="${row.before.label === row.truth ? "is-correct" : "is-wrong"}">${escapeHtml(row.before.label)}</td>
          <td class="${row.after.label === row.truth ? "is-correct" : "is-wrong"}">${escapeHtml(row.after.label)}</td>
          <td>${row.changed ? `${escapeHtml(row.before.label)} → ${escapeHtml(row.after.label)}` : "未变化"}</td>
        </tr>
      `,
    )
    .join("");
  container.innerHTML = `
    <section class="evaluation-summary">
      <strong>本轮结论</strong>
      <p>${escapeHtml(conclusion)} 当前只验证兼容基线，不能替代真实业务验收。</p>
    </section>
    <div class="metric-grid">${metrics}</div>
    <div class="table-surface">
      <table class="data-table">
        <thead><tr><th>固定验证文本</th><th>真实级别</th><th>修正前</th><th>修正后</th><th>变化</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <p class="empty-inline">表格展示前 ${Math.min(20, evaluationRows.length)} 条，共 ${number(evaluationRows.length)} 条固定验证样本。</p>
  `;
}

async function loadComparison() {
  try {
    app.comparison = await api("/api/experiments/human-tuning");
    renderEvaluation();
  } catch (error) {
    toast(error.message, true);
  }
}

async function runEvaluation() {
  if (!(app.data?.stats?.reviewed > 0)) {
    toast("至少需要一条人工确认记录才能计算", true);
    return;
  }
  try {
    await enqueueTask(
      "/api/tasks/human-tuning",
      {},
      $("#runEvaluationButton"),
      "已进入计算队列",
    );
    await loadComparison();
    toast("评估结果已更新");
  } catch (error) {
    toast(error.message, true);
  }
}

function populatePromptEditor(prompt) {
  if (!prompt) return;
  $("#promptName").value = prompt.name || "";
  $("#promptInstructions").value = prompt.instructions || "";
  $("#promptNotes").value = "";
  $("#criteriaFields").innerHTML = (app.data?.labels || [])
    .map(
      (label) => `
        <label class="criteria-item">
          <strong>${escapeHtml(label)}</strong>
          <textarea data-criteria-label="${escapeHtml(label)}">${escapeHtml(prompt.criteria?.[label] || "")}</textarea>
        </label>
      `,
    )
    .join("");
  app.promptVersionLoaded = prompt.version;
}

function renderRules({ resetEditor = false } = {}) {
  if (!app.data) return;
  const active = app.data.active_prompt;
  const versions = app.data.prompts || [];
  $("#activePromptBadge").textContent = active?.version || "内置";
  if (
    resetEditor ||
    !app.promptVersionLoaded ||
    app.promptVersionLoaded !== active?.version
  ) {
    populatePromptEditor(active);
  }
  $("#promptVersionList").innerHTML = versions
    .map(
      (prompt) => `
        <article class="version-card${prompt.is_active ? " is-active" : ""}">
          <div class="version-card-head">
            <div>
              <strong>${escapeHtml(prompt.name)}</strong>
              <small>${escapeHtml(prompt.version)} · ${formatDate(prompt.created_at)}</small>
            </div>
            <button type="button" data-activate-prompt="${prompt.id}" ${prompt.is_active ? "disabled" : ""}>
              ${prompt.is_active ? "当前启用" : "启用"}
            </button>
          </div>
          <p>${escapeHtml(prompt.notes || "没有填写变更说明")}</p>
        </article>
      `,
    )
    .join("");
}

async function savePrompt() {
  const instructions = $("#promptInstructions").value.trim();
  if (instructions.length < 20) {
    toast("判断说明至少需要 20 个字符", true);
    return;
  }
  const criteria = {};
  $$("[data-criteria-label]").forEach((field) => {
    criteria[field.dataset.criteriaLabel] = field.value.trim();
  });
  const button = $("#savePromptButton");
  button.disabled = true;
  button.textContent = "保存中…";
  try {
    const payload = await jsonRequest("/api/prompts", {
      name: $("#promptName").value.trim() || "修改版判断规则",
      instructions,
      criteria,
      notes: $("#promptNotes").value.trim(),
      activate: true,
    });
    app.data.active_prompt = payload.active;
    app.data.prompts = payload.versions;
    renderRules({ resetEditor: true });
    renderServiceGrid();
    toast(`已启用 ${payload.active.version}`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "保存并启用";
  }
}

async function activatePrompt(promptId) {
  try {
    const payload = await api(`/api/prompts/${promptId}/activate`, {
      method: "POST",
    });
    app.data.active_prompt = payload.active;
    app.data.prompts = payload.versions;
    renderRules({ resetEditor: true });
    renderServiceGrid();
    toast(`已切换到 ${payload.active.version}`);
  } catch (error) {
    toast(error.message, true);
  }
}

function validView(view) {
  return ["home", "review", "model", "evaluate", "rules"].includes(view);
}

async function setView(view, { updateUrl = true, batchId } = {}) {
  const next = validView(view) ? view : "home";
  app.view = next;
  renderEnterpriseWorkflow();
  $$("[data-page]").forEach((page) => {
    page.classList.toggle("is-active", page.dataset.page === next);
  });
  $$(".nav-item").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.view === next);
  });
  if (updateUrl) {
    const url = new URL(window.location.href);
    if (next === "home") url.searchParams.delete("view");
    else url.searchParams.set("view", next);
    history.replaceState(null, "", url);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (next === "home") {
    if (app.data) renderHome();
    else await loadState();
  }
  if (next === "review") {
    app.viewingCompletedBatch = false;
    await loadState();
    await loadPolicyBatches(batchId ?? ($("#reviewBatchFilter").value || app.lastPolicyBatch));
    await loadQueue({ selectFirst: !app.selectedId });
  }
  if (next === "model") await loadState();
  if (next === "evaluate") {
    await loadState();
    await loadComparison();
  }
  if (next === "rules") await loadState();
}

function handleClick(event) {
  const viewButton = event.target.closest("[data-view]");
  if (viewButton) {
    event.preventDefault();
    setView(viewButton.dataset.view);
    return;
  }

  const action = event.target.closest("[data-action]")?.dataset.action;
  if (action === "focus-analyze") {
    $("#analyzeWorkspace").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
    window.setTimeout(() => $("#documentText").focus(), 350);
    return;
  }
  if (action === "review-analysis") {
    const recordId = app.analysis?.record?.record_id;
    if (recordId) {
      app.selectedId = recordId;
      setView("review", { batchId: "" });
    }
    return;
  }

  const queueItem = event.target.closest("[data-record-id]");
  if (queueItem) {
    selectRecord(Number(queueItem.dataset.recordId));
    return;
  }

  const pageButton = event.target.closest("[data-queue-page]");
  if (pageButton && !pageButton.disabled) {
    app.queue.page = Number(pageButton.dataset.queuePage);
    app.selectedId = null;
    app.selectedRecord = null;
    loadQueue({ selectFirst: true });
    return;
  }

  const label = event.target.closest("[data-select-label]");
  if (label) {
    app.selectedLabel = label.dataset.selectLabel;
    $$("[data-select-label]").forEach((button) => {
      button.classList.toggle("is-selected", button === label);
    });
    return;
  }

  const nav = event.target.closest("[data-record-nav]");
  if (nav) {
    moveRecord(nav.dataset.recordNav);
    return;
  }

  if (event.target.closest("#saveReviewButton")) {
    saveReview();
    return;
  }
  if (event.target.closest("#extractEntitiesButton")) {
    extractEntities();
    return;
  }
  if (event.target.closest("#reanalyzeButton")) {
    reanalyzeRecord();
    return;
  }

  const deleteButton = event.target.closest("[data-delete-document]");
  if (deleteButton) {
    deleteDocument(Number(deleteButton.dataset.deleteDocument));
    return;
  }

  const promptButton = event.target.closest("[data-activate-prompt]");
  if (promptButton && !promptButton.disabled) {
    activatePrompt(Number(promptButton.dataset.activatePrompt));
  }
}

function bindEvents() {
  document.addEventListener("click", handleClick);
  $("#analyzeButton").addEventListener("click", analyzeDocument);
  $("#documentText").addEventListener("input", (event) => {
    $("#charCount").textContent = number(event.target.value.length);
  });
  $("#knowledgeInput").addEventListener("change", (event) => {
    setCurrentKb(event.target.value);
  });
  $("#knowledgeInput").addEventListener("blur", (event) => {
    setCurrentKb(event.target.value);
  });
  $("#modelKbSelect").addEventListener("change", (event) => {
    setCurrentKb(event.target.value);
  });
  $("#importButton").addEventListener("click", () => $("#csvInput").click());
  $("#csvInput").addEventListener("change", (event) =>
    importCsv(event.target.files[0]),
  );
  $("#workflowStart").addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = $("#workflowKb").value.trim();
    if (!name) {
      $("#workflowKb").focus();
      return;
    }
    setCurrentKb(name);
    await setView("model");
  });
  $("#workflowResume").addEventListener("click", async () => {
    $("#reviewKbFilter").value = "";
    $("#reviewSearch").value = "";
    $("#reviewStatusFilter").value = "pending";
    app.queue.page = 1;
    app.selectedId = null;
    app.selectedRecord = null;
    await setView("review", { batchId: app.lastPolicyBatch });
  });
  $("#workflowAction").addEventListener("click", advanceEnterpriseWorkflow);
  $("#workflowReviewed").addEventListener("click", showCompletedBatchRecords);
  $("#workflowAllPending").addEventListener("click", async () => {
    $("#reviewKbFilter").value = "";
    $("#reviewSearch").value = "";
    $("#reviewStatusFilter").value = "pending";
    $("#reviewBatchFilter").value = "";
    app.queue.page = 1;
    app.selectedId = null;
    app.selectedRecord = null;
    await setView("review", { batchId: "" });
  });
  $("#policyCsvInput").addEventListener("change", (event) => importPolicyCsv(event.target.files[0]));
  $("#reviewBatchFilter").addEventListener("change", async () => {
    try {
      $("#reviewKbFilter").value = "";
      $("#reviewStatusFilter").value = "pending";
      $("#reviewSearch").value = "";
      await loadPolicyBatches();
      await refreshBatchQueue();
    } catch (error) {
      toast(error.message, true);
    }
  });
  $("#batchRetryButton").addEventListener("click", retryPolicyBatch);
  $("#loadDemoButton").addEventListener("click", loadDemo);
  $("#refreshQueueButton").addEventListener("click", () =>
    loadQueue({ selectFirst: false }),
  );
  $("#reviewStatusFilter").addEventListener("change", () => {
    app.queue.page = 1;
    app.selectedId = null;
    app.selectedRecord = null;
    loadQueue({ selectFirst: true });
  });
  $("#reviewKbFilter").addEventListener("change", () => {
    app.queue.page = 1;
    app.selectedId = null;
    app.selectedRecord = null;
    loadQueue({ selectFirst: true });
  });
  let searchTimer = null;
  $("#reviewSearch").addEventListener("input", () => {
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => {
      app.queue.page = 1;
      app.selectedId = null;
      app.selectedRecord = null;
      loadQueue({ selectFirst: true });
    }, 280);
  });
  $("#trainModelButton").addEventListener("click", trainModel);
  $("#reindexButton").addEventListener("click", rebuildIndexes);
  $("#trainBaselineButton").addEventListener("click", trainBaseline);
  $("#toggleDocumentFormButton").addEventListener("click", () => {
    $("#documentForm").hidden = !$("#documentForm").hidden;
  });
  $("#cancelDocumentButton").addEventListener("click", () => {
    $("#documentForm").hidden = true;
  });
  $("#documentForm").addEventListener("submit", saveDocument);
  $("#runEvaluationButton").addEventListener("click", runEvaluation);
  $("#savePromptButton").addEventListener("click", savePrompt);
  $("#resetPromptButton").addEventListener("click", () =>
    populatePromptEditor(app.data?.active_prompt),
  );
  $("#serviceState").addEventListener("click", () => {
    setView("model").then(() => {
      const details = $(".system-details");
      if (details) details.open = true;
    });
  });
  document.addEventListener("keydown", (event) => {
    if (app.view !== "review" || !app.selectedRecord || app.selectedRecord.reviewed || app.reviewSaving) return;
    if (event.target.matches("input, textarea, select, button, a")) return;
    const labels = app.data?.labels || [];
    const selected = Number(event.key);
    if (selected >= 1 && selected <= labels.length) {
      app.selectedLabel = labels[selected - 1];
      $$("[data-select-label]").forEach((button) =>
        button.classList.toggle(
          "is-selected",
          button.dataset.selectLabel === app.selectedLabel,
        ),
      );
      return;
    }
    if (event.key === "ArrowLeft") moveRecord("previous");
    if (event.key === "ArrowRight") moveRecord("next");
    if (event.key === "Enter") {
      event.preventDefault();
      saveReview();
    }
  });
}

async function boot() {
  bindEvents();
  const requested = new URLSearchParams(window.location.search).get("view");
  await setView(validView(requested) ? requested : "home", {
    updateUrl: false,
  });
}

boot().catch((error) => {
  toast(error.message, true);
  $("#serviceState .status-light").classList.add("is-error");
});
