/* ==========================================================================
   LocalMind-SLM · Frontend Application Logic
   自解释状态反馈 · 三层渐进式披露 · 原文逐句溯源核验
   ========================================================================== */

const DOMAIN_COLORS = {
  "AI与工程": "var(--domain-ai)",
  "产品与商业": "var(--domain-biz)",
  "文学与艺术": "var(--domain-lit)",
  "心理学与认知": "var(--domain-psy)",
  "经济与社会": "var(--domain-eco)",
  "历史与哲学": "var(--domain-his)",
  "未分类": "var(--domain-none)",
};

const MODE_LABELS = {
  finetuned: "模型：精准卡片模式（微调）▾",
  base: "模型：通用基础模型 ▾",
  arena: "模型：同屏效果对比 ▾",
};

const state = {
  notes: [],
  filter: "",
  currentFilename: null,
  isCreatingNew: false,
  isDirty: false,
  mode: "finetuned",
  status: null,
  evalCache: null,
  selectedCaseIdx: 0,
  graphData: null,
  pendingRepairedCard: null,
};

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function domainColor(domain) {
  return DOMAIN_COLORS[domain] || "var(--domain-none)";
}

/* --------------------------------------------------------------------------
   1. 反馈组件：Toast、加载态与 Teight 确认弹窗
   -------------------------------------------------------------------------- */
function toast(message, tone = "info") {
  const el = document.createElement("div");
  el.className = "ds-toast";
  el.setAttribute("role", tone === "danger" ? "alert" : "status");
  if (tone === "danger") el.style.color = "var(--danger)";
  el.textContent = message;
  document.body.appendChild(el);
  setTimeout(() => {
    el.style.transition =
      "opacity var(--dur-base) var(--ease-standard), transform var(--dur-base) var(--ease-standard)";
    el.style.opacity = "0";
    el.style.transform = "translate(-50%, 8px)";
    setTimeout(() => el.remove(), 260);
  }, 3200);
}

function setLoading(btn, on, label) {
  btn.dataset.loading = on ? "true" : "false";
  btn.disabled = on;
  btn.setAttribute("aria-busy", String(on));
  if (label) btn.setAttribute("aria-label", label);
  else btn.removeAttribute("aria-label");
}

async function readErrorDetail(res, fallbackMsg) {
  try {
    const body = await res.json();
    if (body && typeof body.detail === "string") return body.detail;
  } catch {
    // 非 JSON 响应回退默认提示
  }
  return `${fallbackMsg}（HTTP ${res.status}）`;
}

let activeDialogResolve = null;
let dialogTriggerEl = null;

function askConfirm({ title, body, confirmText = "确认", cancelText = "取消" }) {
  return new Promise((resolve) => {
    dialogTriggerEl = document.activeElement;
    activeDialogResolve = resolve;
    $("confirm-title").textContent = title;
    $("confirm-body").textContent = body;
    $("confirm-ok").textContent = confirmText;
    $("confirm-cancel").textContent = cancelText;
    $("confirm-backdrop").hidden = false;
    $("confirm-dialog").hidden = false;
    $("confirm-cancel").focus();
  });
}

function closeConfirm(accepted) {
  if (!activeDialogResolve) return;
  const resolve = activeDialogResolve;
  activeDialogResolve = null;
  $("confirm-backdrop").hidden = true;
  $("confirm-dialog").hidden = true;
  if (dialogTriggerEl && typeof dialogTriggerEl.focus === "function") {
    dialogTriggerEl.focus();
  }
  resolve(accepted);
}

$("confirm-cancel").addEventListener("click", () => closeConfirm(false));
$("confirm-ok").addEventListener("click", () => closeConfirm(true));
$("confirm-backdrop").addEventListener("click", () => closeConfirm(false));

/* --------------------------------------------------------------------------
   2. 主题与顶栏真实状态探针（FE-1）
   -------------------------------------------------------------------------- */
const savedTheme = localStorage.getItem("lm_theme");
const prefersDark =
  window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.setAttribute(
  "data-theme",
  savedTheme || (prefersDark ? "dark" : "light")
);

$("btn-theme").addEventListener("click", () => {
  const next =
    document.documentElement.getAttribute("data-theme") === "dark"
      ? "light"
      : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("lm_theme", next);
});

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) throw new Error("状态探测失败");
    const st = await res.json();
    state.status = st;
    renderStatusIndicator(st);
  } catch {
    $("status-dot").className = "status-dot status-dot--offline";
    $("status-text").textContent = "本地后端未连接";
  }
}

function renderStatusIndicator(st) {
  const dot = $("status-dot");
  const text = $("status-text");
  const banner = $("engine-banner");
  const extractBtn = $("btn-extract");
  const chatBtn = $("btn-send-chat");

  if (!st.mlx_available) {
    dot.className = "status-dot status-dot--offline";
    text.textContent = "仅笔记与检索（未安装 MLX）";
    banner.hidden = false;
    banner.className = "inline-banner inline-banner--warn";
    banner.textContent =
      "当前环境未检测到 Apple Silicon MLX 推理引擎：你仍可创建、导入、搜索笔记并查看知识星图，卡片提炼与生成式回答已自动停用。";
    extractBtn.disabled = true;
    extractBtn.setAttribute("aria-disabled", "true");
    chatBtn.disabled = true;
    chatBtn.setAttribute("aria-disabled", "true");
    $("chat-engine-hint").textContent = "当前环境未安装 Apple MLX，问答生成功能不可用";
  } else if (!st.model_cached) {
    dot.className = "status-dot status-dot--accent";
    text.textContent = "首次提炼需缓存约 900MB 本地模型";
    banner.hidden = false;
    banner.className = "inline-banner inline-banner--info";
    banner.textContent =
      "提示：首次点击「提炼卡片」或「提问」时会自动下载并缓存约 900MB 本地小模型权重，缓存完成后即可永久断网运行。";
    extractBtn.disabled = false;
    extractBtn.removeAttribute("aria-disabled");
    chatBtn.disabled = false;
    chatBtn.removeAttribute("aria-disabled");
  } else if (st.lora_adapter_ready) {
    dot.className = "status-dot status-dot--ready";
    text.textContent = "本机离线 · 微调模型就绪";
    banner.hidden = true;
    extractBtn.disabled = false;
    extractBtn.removeAttribute("aria-disabled");
    chatBtn.disabled = false;
    chatBtn.removeAttribute("aria-disabled");
  } else {
    dot.className = "status-dot status-dot--warn";
    text.textContent = "本机离线 · 仅通用基础模型";
    banner.hidden = true;
    extractBtn.disabled = false;
    extractBtn.removeAttribute("aria-disabled");
    chatBtn.disabled = false;
    chatBtn.removeAttribute("aria-disabled");
  }

  $("status-pop-kv").innerHTML = `
    <div class="status-kv__row"><span>推理引擎</span><span class="status-kv__val">${st.mlx_available ? "Apple MLX 已就绪" : "未安装 mlx-lm"}</span></div>
    <div class="status-kv__row"><span>卡片微调权重</span><span class="status-kv__val">${st.lora_adapter_ready ? "已加载就绪" : "未找到（自动回退基础模型）"}</span></div>
    <div class="status-kv__row"><span>本地模型缓存</span><span class="status-kv__val">${st.model_cached ? "已缓存（可完全断网）" : "待首次下载缓存"}</span></div>
    <div class="status-kv__row"><span>笔记存储目录</span><span class="status-kv__val mono">${esc(st.vault_path || st.vault_dir)}</span></div>
    <div class="status-kv__row"><span>当前笔记总数</span><span class="status-kv__val">${st.notes_count} 篇</span></div>
  `;
  $("status-pop-hint").textContent = st.custom_vault
    ? "当前已绑定自定义本地笔记目录，所有改动会直接同步到该文件夹中的 .md 文件。"
    : "所有笔记均为标准 Markdown 文件，可在启动前设置 LOCALMIND_VAULT_DIR 指向你现有的 Obsidian 库目录。";
}

$("btn-status-pill").addEventListener("click", (e) => {
  e.stopPropagation();
  const pop = $("status-popover");
  const nextOpen = pop.hidden;
  pop.hidden = !nextOpen;
  $("btn-status-pill").setAttribute("aria-expanded", String(nextOpen));
});

document.addEventListener("click", (e) => {
  const pop = $("status-popover");
  if (!pop.hidden && !$("status-popover").contains(e.target) && e.target !== $("btn-status-pill")) {
    pop.hidden = true;
    $("btn-status-pill").setAttribute("aria-expanded", "false");
  }
  const modeDisc = $("mode-disclosure");
  if (modeDisc && modeDisc.open && !modeDisc.contains(e.target)) {
    modeDisc.open = false;
  }
});

/* --------------------------------------------------------------------------
   3. 顶栏导航 Tabs（完整 ARIA Roving Tabindex）与全局快捷键
   -------------------------------------------------------------------------- */
const tabs = Array.from(document.querySelectorAll("[role='tab'][data-view]"));

function switchView(name) {
  tabs.forEach((btn) => {
    const active = btn.dataset.view === name;
    btn.setAttribute("aria-selected", String(active));
    btn.setAttribute("tabindex", active ? "0" : "-1");
  });
  document
    .querySelectorAll(".view")
    .forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  if (name === "eval") loadEval();
  if (name === "graph") loadGraph();
  if (name === "chat") renderQuickQuestions();
}

tabs.forEach((btn, idx) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
  btn.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const next =
      tabs[(idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    next.focus();
    switchView(next.dataset.view);
  });
});

/* 模型选项（Tier 2 折叠菜单） */
const modeOptions = Array.from(document.querySelectorAll(".mode-option[data-mode]"));
modeOptions.forEach((opt) => {
  opt.addEventListener("click", () => {
    state.mode = opt.dataset.mode;
    modeOptions.forEach((b) =>
      b.setAttribute("aria-checked", String(b === opt))
    );
    $("mode-summary").textContent = MODE_LABELS[state.mode];
    $("card-pane-title").textContent =
      state.mode === "arena" ? "微调版 vs 基础模型对比" : "阅读知识卡片";
    $("mode-disclosure").open = false;
  });
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (activeDialogResolve) {
      e.preventDefault();
      closeConfirm(false);
      return;
    }
    if (!$("status-popover").hidden) {
      $("status-popover").hidden = true;
      $("btn-status-pill").setAttribute("aria-expanded", "false");
    }
    if ($("mode-disclosure").open) {
      $("mode-disclosure").open = false;
    }
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    switchView("vault");
    $("note-search").focus();
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
    if ($("view-vault").classList.contains("active")) {
      e.preventDefault();
      saveCurrentNote();
    }
  }
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    if ($("view-vault").classList.contains("active") && !$("btn-extract").disabled) {
      e.preventDefault();
      $("btn-extract").click();
    }
  }
});

/* --------------------------------------------------------------------------
   4. 未保存脏状态追踪（FE-2）与多文件批量导入
   -------------------------------------------------------------------------- */
function markDirty(dirty) {
  state.isDirty = dirty;
  const statusEl = $("editor-status");
  statusEl.classList.toggle("status-line--dirty", dirty);
  if (dirty) {
    const target = state.currentFilename ? state.currentFilename : "新笔记草稿";
    statusEl.textContent = `${target} · 有未保存修改（按 ⌘S 保存，或点「提炼卡片」自动保存）`;
  }
}

async function confirmDiscardIfDirty() {
  if (!state.isDirty) return true;
  return askConfirm({
    title: "放弃未保存的笔记修改？",
    body: "当前编辑器中有尚未保存的内容，切换后这些改动将会丢失。",
    confirmText: "放弃修改",
    cancelText: "继续编辑",
  });
}

function updateCharCount() {
  const len = $("note-content").value.trim().length;
  $("char-count").textContent = `${len} 字`;
}

$("note-title").addEventListener("input", () => markDirty(true));
$("note-content").addEventListener("input", () => {
  updateCharCount();
  markDirty(true);
});

$("note-search").addEventListener("input", (e) => {
  state.filter = e.target.value.trim().toLowerCase();
  renderNoteList();
});

const dz = $("drop-zone");
const fi = $("file-input");

dz.addEventListener("click", () => fi.click());
dz.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fi.click();
  }
});
dz.addEventListener("dragover", (e) => {
  e.preventDefault();
  dz.classList.add("dragover");
});
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", async (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    await uploadFiles(Array.from(e.dataTransfer.files));
  }
});
fi.addEventListener("change", async () => {
  if (fi.files.length) {
    await uploadFiles(Array.from(fi.files));
    fi.value = "";
  }
});

$("btn-empty-create").addEventListener("click", () => startNewNote());
$("btn-empty-import").addEventListener("click", () => fi.click());

async function uploadFiles(files) {
  const wrap = $("import-progress-wrap");
  const label = $("import-progress-label");
  const bar = $("import-progress-bar");
  wrap.hidden = false;
  bar.style.width = "0%";

  let lastImportedFilename = null;
  let successCount = 0;
  const failures = [];

  for (let i = 0; i < files.length; i += 1) {
    const file = files[i];
    label.textContent = `正在导入 (${i + 1}/${files.length})：${file.name}`;
    bar.style.width = `${Math.round(((i + 0.5) / files.length) * 100)}%`;

    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      if (!res.ok) {
        const detail = await readErrorDetail(res, "文件导入失败");
        failures.push(`${file.name}（${detail}）`);
        continue;
      }
      const data = await res.json();
      lastImportedFilename = data.note.filename;
      successCount += 1;
    } catch (err) {
      failures.push(`${file.name}（${err.message}）`);
    }
    bar.style.width = `${Math.round(((i + 1) / files.length) * 100)}%`;
  }

  setTimeout(() => {
    wrap.hidden = true;
  }, 500);

  if (successCount > 0) {
    state.graphData = null;
    state.isDirty = false;
    state.isCreatingNew = false;
    await loadNotes(lastImportedFilename);
    await refreshStatus();
  }

  if (failures.length === 0) {
    toast(
      successCount === 1
        ? "已导入 1 篇本地笔记"
        : `已批量导入 ${successCount} 篇本地笔记`
    );
  } else if (successCount > 0) {
    toast(
      `成功导入 ${successCount} 篇，${failures.length} 篇失败：${failures[0]}`,
      "danger"
    );
  } else {
    toast(`导入失败：${failures[0]}`, "danger");
  }
}

/* --------------------------------------------------------------------------
   5. 笔记列表、空库切换与阅读编辑流
   -------------------------------------------------------------------------- */
function syncEmptyWorkspaceVisibility() {
  const showEmptyGuide = state.notes.length === 0 && !state.isCreatingNew;
  $("vault-empty-guide").hidden = !showEmptyGuide;
  $("editor-workspace").hidden = showEmptyGuide;
  $("card-pane").hidden = showEmptyGuide;
}

async function loadNotes(selectFilename = null) {
  const res = await fetch("/api/notes");
  if (!res.ok) throw new Error("加载笔记列表失败");
  const data = await res.json();
  state.notes = data.notes || [];
  $("note-count").textContent = state.notes.length;
  syncEmptyWorkspaceVisibility();
  renderNoteList();
  renderQuickQuestions();

  if (selectFilename) {
    await selectNote(selectFilename, { skipDirtyCheck: true });
  } else if (
    state.currentFilename &&
    state.notes.some((n) => n.filename === state.currentFilename)
  ) {
    await selectNote(state.currentFilename, { skipDirtyCheck: true });
  } else if (!state.isCreatingNew && state.notes.length > 0) {
    await selectNote(state.notes[0].filename, { skipDirtyCheck: true });
  }
}

function renderNoteList() {
  const el = $("note-list");
  const list = state.notes.filter((n) => {
    if (!state.filter) return true;
    const hay = `${n.title} ${n.domain} ${(n.tags || []).join(" ")}`.toLowerCase();
    return hay.includes(state.filter);
  });

  if (!list.length) {
    el.innerHTML = state.filter
      ? `<div class="ds-empty" style="padding:var(--space-6) var(--space-4);">
           <div class="ds-empty__title" style="font-size:var(--text-md);">没有匹配的笔记</div>
           <p class="ds-empty__text" style="font-size:var(--text-sm);">试试搜索其他标题、领域或标签关键词。</p>
         </div>`
      : `<div class="ds-caption" style="padding:var(--space-4);text-align:center;">暂无已保存笔记</div>`;
    return;
  }

  el.innerHTML = list
    .map((n) => {
      const active = n.filename === state.currentFilename;
      return `
        <div class="note-item ${active ? "active" : ""}" role="option" aria-selected="${active}" tabindex="0" data-fn="${esc(n.filename)}">
          <div class="note-item-title">${esc(n.title)}</div>
          <div class="note-item-meta">
            <span class="note-item-domain">
              <span class="domain-dot" style="background:${domainColor(n.domain)}"></span>
              <span class="ds-truncate">${esc(n.domain)}</span>
            </span>
            <span>${n.card ? "已有卡片" : "待提炼"}</span>
          </div>
        </div>`;
    })
    .join("");

  el.querySelectorAll(".note-item").forEach((item) => {
    const open = () => selectNote(item.dataset.fn);
    item.addEventListener("click", open);
    item.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
  });
}

async function selectNote(filename, opts = {}) {
  if (!opts.skipDirtyCheck && filename !== state.currentFilename) {
    const ok = await confirmDiscardIfDirty();
    if (!ok) return;
  }
  const note = state.notes.find((n) => n.filename === filename);
  if (!note) return;

  state.isCreatingNew = false;
  state.currentFilename = filename;
  state.pendingRepairedCard = null;
  syncEmptyWorkspaceVisibility();

  $("note-title").value = note.title;
  $("note-content").value = note.content;
  updateCharCount();
  markDirty(false);
  $("editor-status").textContent = `${note.filename} · 更新于 ${note.updated_at}（.md 兼容 Obsidian）`;
  renderNoteList();

  if (note.card) {
    renderCard(note.card, null, null);
  } else {
    renderEmptyCardPrompt("点击「提炼卡片」，从当前笔记中提取核心论点、原文金句与行动建议。");
  }

  try {
    const relRes = await fetch("/api/related/" + encodeURIComponent(filename));
    const relData = await relRes.json();
    renderRelated(relData.related || [], note.tags || []);
  } catch {
    renderRelated([], []);
  }
}

function renderEmptyCardPrompt(message) {
  $("extract-meta").textContent = "";
  $("card-container").innerHTML = `
    <div class="ds-empty" style="padding:var(--space-7) var(--space-4);">
      <div class="ds-empty__title" style="font-size:var(--text-md);">尚未生成知识卡片</div>
      <p class="ds-empty__text" style="font-size:var(--text-sm);">${esc(message)}</p>
    </div>`;
}

async function startNewNote() {
  const ok = await confirmDiscardIfDirty();
  if (!ok) return;

  state.isCreatingNew = true;
  state.currentFilename = null;
  state.pendingRepairedCard = null;
  syncEmptyWorkspaceVisibility();

  $("note-title").value = "";
  $("note-content").value = "";
  updateCharCount();
  markDirty(false);
  $("editor-status").textContent = "新建笔记草稿 · 保存后生成标准 .md 文件";
  renderEmptyCardPrompt("输入或粘贴读书摘录后，点击「提炼卡片」将自动保存笔记并生成卡片。");
  renderRelated([], []);
  renderNoteList();
  $("note-title").focus();
}

$("btn-new-note").addEventListener("click", () => startNewNote());

/* --------------------------------------------------------------------------
   6. 卡片渲染、逐句原文溯源定位与容错兜底确认（FE-3）
   -------------------------------------------------------------------------- */
function locateQuoteInEditor(quoteText) {
  const editor = $("note-content");
  const full = editor.value;
  if (!full || !quoteText) return false;

  const trimmed = quoteText.trim();
  let idx = full.indexOf(trimmed);
  let len = trimmed.length;

  if (idx === -1) {
    // 尝试去掉首尾标点或取核心片段定位
    const frag = trimmed.replace(/^[“"「『]+|[”"」』。！？；]+$/g, "").slice(0, 14);
    if (frag.length >= 4) {
      idx = full.indexOf(frag);
      len = frag.length;
    }
  }

  if (idx === -1) {
    toast("未在左侧正文中找到逐字一致的片段，可能是模型概括表述");
    return false;
  }

  editor.focus();
  editor.setSelectionRange(idx, idx + len);
  const ratio = idx / Math.max(full.length, 1);
  editor.scrollTop = Math.max(0, ratio * editor.scrollHeight - editor.clientHeight * 0.35);
  return true;
}

function buildFaithfulnessHtml(faithfulness) {
  if (!faithfulness) return "";
  const details = faithfulness.quote_details || [];
  const groundedCount = details.filter((q) => q.grounded).length;
  const totalQuotes = details.length;

  let badgeClass = "ds-badge--success";
  let headline = "高可信";
  let subline = totalQuotes
    ? `${groundedCount}/${totalQuotes} 句金句出自原文`
    : "核心观点与原文高度吻合";

  if (faithfulness.grade === "B") {
    badgeClass = "ds-badge--warning";
    headline = "部分概括";
    subline = "部分金句为模型提炼改写，建议点击核对";
  } else if (faithfulness.grade === "C") {
    badgeClass = "ds-badge--danger";
    headline = "需人工核对";
    subline = "引文与原文逐字重合度较低";
  }

  return `
    <details class="faith-disclosure">
      <summary>
        <span>原文核验 · <strong>${headline}</strong>（${esc(subline)}）</span>
        <span class="ds-badge ${badgeClass}">溯源明细 ▾</span>
      </summary>
      <div class="faith-details">
        <div>金句原文匹配率：${(faithfulness.quote_grounding_rate * 100).toFixed(0)}% · 论点词汇锚定度：${(faithfulness.claim_groundedness * 100).toFixed(0)}%</div>
        <div>点击下方标有「点击定位原文」的金句，可在左侧编辑器高亮对应原句。</div>
      </div>
    </details>`;
}

function renderCard(card, meta, faithfulness) {
  const metaEl = $("extract-meta");
  if (!meta) {
    metaEl.innerHTML = `<span class="ds-badge">已写入笔记头部</span>`;
  } else if (meta.repaired && !meta.saved_to_vault) {
    metaEl.innerHTML = `<span class="ds-badge ds-badge--warning">待确认后写入</span>`;
  } else {
    metaEl.innerHTML = `<span class="ds-badge ds-badge--success">${meta.saved_to_vault ? "已写入笔记头部" : "结构完整"}</span>`;
  }

  const modeFallbackBanner =
    meta && meta.requested_mode === "finetuned" && meta.mode === "base"
      ? `<div class="inline-banner inline-banner--info">
           <span>本机尚未放入微调权重（adapters.safetensors），本次卡片由通用基础模型生成。</span>
         </div>`
      : "";

  const repairedBanner =
    meta && meta.repaired && !meta.saved_to_vault
      ? `<div class="inline-banner inline-banner--warn">
           <span>模型本次输出结构不完整，部分字段由本地句子截取兜底；为保护你的 Obsidian 原文件，暂未自动写入笔记头部。</span>
           ${state.currentFilename ? `<button class="ds-btn ds-btn--secondary ds-btn--sm" id="btn-confirm-repaired" type="button">确认无误，写入笔记</button>` : ""}
         </div>`
      : "";

  const quoteDetails = faithfulness?.quote_details || [];
  const quotesHtml = (card.key_quotes || [])
    .map((q, idx) => {
      const qd = quoteDetails[idx];
      const isGrounded = qd ? Boolean(qd.grounded) : true;
      const cls = isGrounded
        ? "quote-box quote-box--grounded"
        : "quote-box quote-box--paraphrased";
      const metaHint = !qd
        ? `<span class="quote-meta"><span>点击在正文中定位核对</span></span>`
        : isGrounded
          ? `<span class="quote-meta"><span>原文匹配 ${(qd.score * 100).toFixed(0)}%</span><span>点击定位原文 →</span></span>`
          : `<span class="quote-meta"><span>模型概括（原文重合 ${(qd.score * 100).toFixed(0)}%）</span><span>建议核对原文</span></span>`;
      return `
        <div class="${cls}" role="button" tabindex="0" data-quote="${esc(q)}">
          <div>“${esc(q)}”</div>
          ${metaHint}
        </div>`;
    })
    .join("");

  /* Tier 3：将耗时、tok/s、Strict JSON 与原始 JSON 折叠到底部诊断面板 */
  const diagHtml = meta
    ? `<details class="diag-disclosure">
         <summary>
           <span>推理诊断详情（${meta.mode === "finetuned" ? "微调模型" : "基础模型"} · ${meta.latency_sec}s）</span>
           <span>展开 ▾</span>
         </summary>
         <div class="diag-body">
           <div class="ds-caption mono">
             一次格式合规: ${meta.strict_json_valid ? "是" : "否"} · 规则兜底: ${meta.repaired ? "是" : "否"} · 速度: ${meta.tokens_per_sec} tok/s
           </div>
           <pre class="raw-pre">${esc(meta.raw_output)}</pre>
         </div>
       </details>`
    : "";

  $("card-container").innerHTML = `
    <div class="kcard">
      ${modeFallbackBanner}
      ${repairedBanner}
      ${buildFaithfulnessHtml(faithfulness)}
      <div class="kcard-head">
        <div class="kcard-title">${esc(card.title)}</div>
        <span class="ds-badge">${esc(card.domain)}</span>
      </div>
      <div class="kcard-summary">${esc(card.summary)}</div>
      <div>
        <div class="kcard-label">核心论点</div>
        <ul>${(card.core_arguments || []).map((a) => `<li>${esc(a)}</li>`).join("")}</ul>
      </div>
      <div>
        <div class="kcard-label">原文关键句</div>
        <div class="quote-list">${quotesHtml}</div>
      </div>
      <div>
        <div class="kcard-label">延伸思考与行动</div>
        <ul>${(card.action_items || []).map((a) => `<li>${esc(a)}</li>`).join("")}</ul>
      </div>
      <div class="tag-row">
        ${(card.tags || []).map((t) => `<span class="ds-badge">#${esc(t)}</span>`).join("")}
      </div>
      <div class="kcard-footer">
        <button class="ds-btn ds-btn--secondary ds-btn--sm" id="btn-ask-about-card" type="button">围绕这篇笔记提问 →</button>
      </div>
      ${diagHtml}
    </div>
  `;

  $("card-container")
    .querySelectorAll(".quote-box[data-quote]")
    .forEach((box) => {
      const locate = () => locateQuoteInEditor(box.dataset.quote);
      box.addEventListener("click", locate);
      box.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          locate();
        }
      });
    });

  const askBtn = $("btn-ask-about-card");
  if (askBtn) {
    askBtn.addEventListener("click", () => {
      switchView("chat");
      const inp = $("chat-input");
      inp.value = `《${card.title}》的核心观点是什么？有哪些值得实践的启发？`;
      inp.focus();
    });
  }

  const confirmBtn = $("btn-confirm-repaired");
  if (confirmBtn && state.currentFilename) {
    state.pendingRepairedCard = card;
    confirmBtn.addEventListener("click", async () => {
      setLoading(confirmBtn, true, "写入中");
      try {
        const res = await fetch(
          "/api/notes/" + encodeURIComponent(state.currentFilename) + "/card",
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              card: state.pendingRepairedCard,
              content: $("note-content").value.trim(),
            }),
          }
        );
        if (!res.ok) throw new Error(await readErrorDetail(res, "写入卡片失败"));
        state.pendingRepairedCard = null;
        state.graphData = null;
        await loadNotes(state.currentFilename);
        toast("已将确认后的知识卡片写入笔记头部");
      } catch (err) {
        toast("写入失败：" + err.message, "danger");
      } finally {
        setLoading(confirmBtn, false);
      }
    });
  }
}

function renderArena(data) {
  $("extract-meta").innerHTML = `<span class="ds-badge ds-badge--accent">同屏对比完成</span>`;
  const gradeLabel = (g) =>
    g === "A" ? "高可信" : g === "B" ? "部分概括" : "需核对";

  const renderSide = (title, r) => `
    <div class="arena-box">
      <div class="arena-head">
        <span>${esc(title)}</span>
        <span class="ds-badge ds-badge--${r.strict_json_valid ? "success" : "warning"}">${r.strict_json_valid ? "一次格式合规" : "触发格式清洗"}</span>
      </div>
      <div class="tag-row">
        <span class="ds-badge">领域 · ${esc(r.card.domain)}</span>
        <span class="ds-badge">原文核验 · ${gradeLabel(r.faithfulness.grade)}（${(r.faithfulness.quote_grounding_rate * 100).toFixed(0)}%）</span>
      </div>
      <div class="arena-title">${esc(r.card.title)}</div>
      <div class="arena-summary">${esc(r.card.summary)}</div>
      <details class="diag-disclosure">
        <summary><span>查看原始模型输出（${r.latency_sec}s · ${r.tokens_per_sec} tok/s）</span><span>▾</span></summary>
        <div class="diag-body"><pre class="raw-pre">${esc(r.raw_output)}</pre></div>
      </details>
    </div>
  `;

  $("card-container").innerHTML = `
    <div class="arena-grid">
      ${renderSide("精准卡片模式（微调版）", data.finetuned)}
      ${renderSide("通用基础模型（未微调）", data.base)}
    </div>
  `;
}

function formatMatchReasons(item, currentTags = []) {
  const parts = [];
  const terms = (item.matched_terms || []).slice(0, 3);
  if (terms.length) {
    parts.push(`共同关键词：${terms.join("、")}`);
  }
  const curSet = new Set(currentTags);
  const sharedTags = (item.tags || []).filter((t) => curSet.has(t));
  if (sharedTags.length) {
    parts.push(`共享标签 #${sharedTags.slice(0, 2).join(" #")}`);
  }
  return parts.join(" · ");
}

function renderRelated(items, currentTags = []) {
  const el = $("related-container");
  if (!items.length) {
    el.innerHTML = `<div class="ds-caption">暂无关联旧笔记</div>`;
    return;
  }

  el.innerHTML = items
    .map((r) => {
      const reason = formatMatchReasons(r, currentTags);
      return `
        <div class="related-card" role="button" tabindex="0" data-fn="${esc(r.filename)}">
          <div class="related-title">
            <span class="ds-truncate">《${esc(r.title)}》</span>
            <span class="ds-caption">${esc(r.domain)}</span>
          </div>
          ${reason ? `<div class="related-reason">${esc(reason)}</div>` : ""}
          <div class="related-snip">${esc(r.snippet)}</div>
        </div>
      `;
    })
    .join("");

  el.querySelectorAll(".related-card").forEach((cardEl) => {
    const open = () => selectNote(cardEl.dataset.fn);
    cardEl.addEventListener("click", open);
    cardEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
  });
}

/* --------------------------------------------------------------------------
   7. 保存、删除（Teight Dialog）与一键“自动保存并提炼”
   -------------------------------------------------------------------------- */
async function saveCurrentNote({ silent = false } = {}) {
  const content = $("note-content").value.trim();
  if (!content) {
    toast("请先输入笔记正文内容", "danger");
    return null;
  }
  const fallbackTitle = content.split(/\n/)[0].replace(/^[#>*-\s]+/, "").slice(0, 24);
  const title = $("note-title").value.trim() || fallbackTitle || "未命名读书笔记";
  $("note-title").value = title;

  const btn = $("btn-save-note");
  setLoading(btn, true, "保存中");
  try {
    const isUpdate = Boolean(state.currentFilename);
    const url = isUpdate
      ? "/api/notes/" + encodeURIComponent(state.currentFilename)
      : "/api/notes";
    const res = await fetch(url, {
      method: isUpdate ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content }),
    });
    if (!res.ok) throw new Error(await readErrorDetail(res, "保存失败"));
    const data = await res.json();
    state.currentFilename = data.note.filename;
    state.isCreatingNew = false;
    markDirty(false);
    state.graphData = null;
    await loadNotes(data.note.filename);
    await refreshStatus();
    if (!silent) {
      toast(isUpdate ? "已保存笔记修改" : `已创建本地笔记 ${data.note.filename}`);
    }
    return data.note;
  } catch (err) {
    toast("保存失败：" + err.message, "danger");
    return null;
  } finally {
    setLoading(btn, false);
  }
}

$("btn-save-note").addEventListener("click", () => saveCurrentNote());

$("btn-delete-note").addEventListener("click", async () => {
  if (!state.currentFilename) {
    if (state.isCreatingNew || $("note-content").value.trim()) {
      const discard = await askConfirm({
        title: "清空当前未保存草稿？",
        body: "当前草稿尚未保存为本地文件，清空后无法恢复。",
        confirmText: "清空草稿",
        cancelText: "保留",
      });
      if (!discard) return;
      state.isCreatingNew = false;
      markDirty(false);
      $("note-title").value = "";
      $("note-content").value = "";
      updateCharCount();
      await loadNotes();
    } else {
      toast("当前没有可删除的已保存笔记", "danger");
    }
    return;
  }

  const currentNote = state.notes.find((n) => n.filename === state.currentFilename);
  const displayTitle = currentNote ? `《${currentNote.title}》（${state.currentFilename}）` : state.currentFilename;
  const confirmed = await askConfirm({
    title: "删除本地 Markdown 笔记？",
    body: `即将从本机目录永久删除 ${displayTitle}，此操作不可撤销。`,
    confirmText: "确认删除",
    cancelText: "取消",
  });
  if (!confirmed) return;

  const btn = $("btn-delete-note");
  setLoading(btn, true, "删除中");
  try {
    const res = await fetch(
      "/api/notes/" + encodeURIComponent(state.currentFilename),
      { method: "DELETE" }
    );
    if (!res.ok) throw new Error(await readErrorDetail(res, "删除失败"));
    state.currentFilename = null;
    state.isCreatingNew = false;
    markDirty(false);
    state.graphData = null;
    $("note-title").value = "";
    $("note-content").value = "";
    updateCharCount();
    await loadNotes();
    await refreshStatus();
    toast("已从本机删除该篇笔记");
  } catch (err) {
    toast("删除失败：" + err.message, "danger");
  } finally {
    setLoading(btn, false);
  }
});

$("btn-extract").addEventListener("click", async () => {
  const content = $("note-content").value.trim();
  if (content.length < 10) {
    toast("请至少输入 10 个字的读书摘录或笔记正文", "danger");
    return;
  }

  // 防丢稿：若为未保存新稿或存在未保存修改，自动先保存正文到 .md 再执行提炼
  if (!state.currentFilename || state.isDirty) {
    const saved = await saveCurrentNote({ silent: true });
    if (!saved) return;
  }

  const btn = $("btn-extract");
  const isFirstDownload = state.status && state.status.mlx_available && !state.status.model_cached;
  if (isFirstDownload) {
    $("card-container").innerHTML = `
      <div class="ds-card" style="padding:var(--space-5);display:flex;flex-direction:column;gap:var(--space-3);">
        <div style="font-weight:var(--weight-semibold);">正在首次准备本地模型权重…</div>
        <div class="ds-progress ds-progress--indeterminate"><div class="ds-progress__bar"></div></div>
        <div class="ds-caption">首次运行需下载并缓存约 900MB 本地模型，完成后后续每次提炼仅需约 2 秒且可完全断网使用。</div>
      </div>`;
  }

  setLoading(btn, true, state.mode === "arena" ? "对比运行中" : "提炼卡片中");
  try {
    if (state.mode === "arena") {
      const res = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: content }),
      });
      if (!res.ok) throw new Error(await readErrorDetail(res, "对比推理失败"));
      renderArena(await res.json());
    } else {
      const res = await fetch("/api/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: content,
          mode: state.mode,
          save_to_filename: state.currentFilename,
        }),
      });
      if (!res.ok) throw new Error(await readErrorDetail(res, "提炼卡片失败"));
      const data = await res.json();
      const currentNote = state.notes.find((n) => n.filename === state.currentFilename);

      if (data.saved_to_vault && state.currentFilename) {
        state.graphData = null;
        await loadNotes(state.currentFilename);
      }
      renderCard(data.card, data, data.faithfulness);
      renderRelated(data.related_notes || [], data.card?.tags || currentNote?.tags || []);
      await refreshStatus();
    }
  } catch (err) {
    toast(err.message, "danger");
  } finally {
    setLoading(btn, false);
  }
});

/* --------------------------------------------------------------------------
   8. 知识星图（语义变量染色 + 脏状态拦截跳转）
   -------------------------------------------------------------------------- */
async function loadGraph() {
  try {
    let data = state.graphData;
    if (!data) {
      const res = await fetch("/api/graph");
      if (!res.ok) throw new Error(await readErrorDetail(res, "图谱计算失败"));
      data = await res.json();
      state.graphData = data;
    }
    drawGraph(data);
  } catch (err) {
    toast("星图加载失败：" + err.message, "danger");
  }
}

function drawGraph({ nodes, edges }) {
  const svg = $("graph-svg");
  if (!nodes.length) {
    svg.innerHTML = `<text x="50%" y="50%" text-anchor="middle" fill="var(--label-2)" style="font-size:var(--text-md);">导入或创建至少 2 篇笔记后即可查看关联星图</text>`;
    $("graph-legend").innerHTML = "";
    return;
  }

  const rect = svg.getBoundingClientRect();
  const W = Math.max(rect.width, 720);
  const H = Math.max(rect.height, 460);
  const cx = W / 2;
  const cy = H / 2;
  const R = Math.min(W, H) * 0.34;

  const pos = {};
  nodes.forEach((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(nodes.length, 1) - Math.PI / 2;
    pos[n.id] = { x: cx + R * Math.cos(angle), y: cy + R * Math.sin(angle) };
  });

  const edgeHtml = edges
    .map((e) => {
      const a = pos[e.source];
      const b = pos[e.target];
      if (!a || !b) return "";
      const opacity = Math.min(0.85, 0.2 + e.weight * 2.5);
      return `<line class="g-edge" data-a="${esc(e.source)}" data-b="${esc(e.target)}" data-base-opacity="${opacity}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="var(--separator-strong)" stroke-width="${1 + e.weight * 4}" stroke-opacity="${opacity}" stroke-linecap="round" />`;
    })
    .join("");

  const nodeHtml = nodes
    .map((n) => {
      const p = pos[n.id];
      const col = domainColor(n.domain);
      return `
        <g class="g-node" tabindex="0" role="button" aria-label="打开笔记 ${esc(n.title)}" data-id="${esc(n.id)}" style="cursor:pointer;">
          <circle cx="${p.x}" cy="${p.y}" r="18" fill="${col}" fill-opacity="0.16" />
          <circle cx="${p.x}" cy="${p.y}" r="8" fill="${col}" stroke="var(--surface)" stroke-width="2" />
          <text x="${p.x}" y="${p.y + 30}" text-anchor="middle" fill="var(--label)" style="font-size:var(--text-sm);font-weight:var(--weight-semibold);">${esc(n.title.slice(0, 14))}</text>
          <text x="${p.x}" y="${p.y + 46}" text-anchor="middle" fill="var(--label-2)" style="font-size:var(--text-xs);">${esc(n.domain)}</text>
        </g>
      `;
    })
    .join("");

  svg.innerHTML = edgeHtml + nodeHtml;
  svg.querySelectorAll(".g-node").forEach((g) => {
    g.addEventListener("mouseenter", () => {
      const id = g.dataset.id;
      svg.querySelectorAll(".g-edge").forEach((l) => {
        const hit = l.dataset.a === id || l.dataset.b === id;
        l.setAttribute("stroke", hit ? "var(--accent)" : "var(--separator-strong)");
        l.setAttribute("stroke-opacity", hit ? "0.95" : "0.12");
      });
    });
    g.addEventListener("mouseleave", () => {
      svg.querySelectorAll(".g-edge").forEach((l) => {
        l.setAttribute("stroke", "var(--separator-strong)");
        l.setAttribute("stroke-opacity", l.dataset.baseOpacity || "0.45");
      });
    });
    const jump = async () => {
      switchView("vault");
      await selectNote(g.dataset.id);
    };
    g.addEventListener("click", jump);
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        jump();
      }
    });
  });

  const domains = [...new Set(nodes.map((n) => n.domain))];
  $("graph-legend").innerHTML = domains
    .map(
      (d) =>
        `<span class="legend-item"><span class="legend-dot" style="background:${domainColor(d)}"></span>${esc(d)}</span>`
    )
    .join("");
}

$("btn-refresh-graph").addEventListener("click", async () => {
  state.graphData = null;
  const btn = $("btn-refresh-graph");
  setLoading(btn, true, "刷新中");
  try {
    await loadGraph();
  } finally {
    setLoading(btn, false);
  }
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  if (!$("view-graph").classList.contains("active") || !state.graphData) return;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => drawGraph(state.graphData), 160);
});

/* --------------------------------------------------------------------------
   9. 笔记问答：基于当前库动态生成提问 + 透明溯源与零命中引导
   -------------------------------------------------------------------------- */
function renderQuickQuestions() {
  const wrap = $("quick-questions");
  if (!wrap) return;
  if (!state.notes.length) {
    wrap.innerHTML = "";
    return;
  }

  const suggestions = [];
  const first = state.notes[0];
  suggestions.push(`总结《${first.title}》的核心观点与实践启发`);
  if (state.notes.length >= 2) {
    const second = state.notes[1];
    suggestions.push(`《${first.title}》和《${second.title}》有哪些共通的思考？`);
  }
  wrap.innerHTML = suggestions
    .map((q) => `<button class="ds-chip quick-q" type="button">${esc(q)}</button>`)
    .join("");
  wrap.querySelectorAll(".quick-q").forEach((btn) => {
    btn.addEventListener("click", () => sendChat(btn.textContent));
  });
}

async function sendChat(question) {
  const q = question.trim();
  if (!q) return;

  const topK = Number($("chat-topk").value) || 3;
  const box = $("chat-messages");
  box.insertAdjacentHTML("beforeend", `<div class="msg msg-user">${esc(q)}</div>`);

  const botEl = document.createElement("div");
  botEl.className = "msg msg-bot";
  botEl.innerHTML = `
    <div class="ans-text">正在本地笔记库中检索相关段落…</div>
    <div class="citations" hidden>
      <div class="citations__pills"></div>
      <div class="citations__foot"></div>
    </div>`;
  box.appendChild(botEl);
  box.scrollTop = box.scrollHeight;

  const ansEl = botEl.querySelector(".ans-text");
  const citeWrap = botEl.querySelector(".citations");
  const pillsEl = botEl.querySelector(".citations__pills");
  const footEl = botEl.querySelector(".citations__foot");
  const sendBtn = $("btn-send-chat");
  setLoading(sendBtn, true, "生成回答中");

  let fullText = "";
  let citationCount = 0;

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, top_k: topK }),
    });
    if (!res.ok || !res.body) {
      throw new Error(await readErrorDetail(res, "问答请求失败"));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    const handleFrame = (frame) => {
      const lines = frame.split("\n");
      let ev = "message";
      let dataStr = "";
      for (const l of lines) {
        if (l.startsWith("event:")) ev = l.slice(6).trim();
        if (l.startsWith("data:")) dataStr += l.slice(5).trim();
      }
      if (!dataStr) return;
      const payload = JSON.parse(dataStr);

      if (ev === "citations") {
        const list = payload.citations || [];
        citationCount = list.length;
        if (list.length) {
          citeWrap.hidden = false;
          pillsEl.innerHTML = list
            .map((c) => {
              const terms = (c.matched_terms || []).slice(0, 2);
              const reasonTip = terms.length
                ? `命中关键词：${terms.join("、")}${c.snippet ? " · " + c.snippet : ""}`
                : c.snippet || c.filename;
              return `<span class="cite-pill" role="button" tabindex="0" title="${esc(reasonTip)}" data-fn="${esc(c.filename)}">《${esc(c.title || c.filename)}》${terms.length ? " · " + esc(terms.join("/")) : ""}</span>`;
            })
            .join("");
          pillsEl.querySelectorAll(".cite-pill").forEach((pill) => {
            const open = async () => {
              switchView("vault");
              await selectNote(pill.dataset.fn);
            };
            pill.addEventListener("click", open);
            pill.addEventListener("keydown", (e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                open();
              }
            });
          });
        }
        ansEl.textContent = "";
      } else if (ev === "token") {
        fullText += payload.text;
        ansEl.textContent = fullText;
        box.scrollTop = box.scrollHeight;
      } else if (ev === "error") {
        throw new Error(payload.error || "本机生成回答中断");
      } else if (ev === "done") {
        citeWrap.hidden = false;
        if (payload.mode === "offline-retrieval" || citationCount === 0) {
          footEl.innerHTML = `
            <span>本次未在本地笔记中检索到匹配段落（未调用模型生成，避免凭空编造）</span>
            <button class="ds-btn ds-btn--secondary ds-btn--sm btn-create-from-q" type="button">新建相关笔记 →</button>
          `;
          const createBtn = footEl.querySelector(".btn-create-from-q");
          if (createBtn) {
            createBtn.addEventListener("click", async () => {
              switchView("vault");
              await startNewNote();
              $("note-title").value = q.slice(0, 36);
            });
          }
        } else {
          footEl.innerHTML = `
            <span>基于 ${citationCount} 篇本地笔记生成 · 点击上方书名可回看原文</span>
            <details class="cite-perf">
              <summary>性能诊断 ▾</summary>
              <span class="mono">首字 ${payload.ttft_sec}s · 总耗时 ${payload.latency_sec}s · ${payload.tokens_per_sec} tok/s</span>
            </details>
          `;
        }
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const frames = buf.split("\n\n");
      buf = frames.pop();
      for (const frame of frames) handleFrame(frame);
    }
    buf += decoder.decode();
    if (buf.trim()) handleFrame(buf);
    await refreshStatus();
  } catch (err) {
    ansEl.textContent = "未能完成回答：" + err.message;
  } finally {
    setLoading(sendBtn, false);
  }
}

$("btn-send-chat").addEventListener("click", () => {
  const inp = $("chat-input");
  sendChat(inp.value);
  inp.value = "";
});

$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.isComposing && !$("btn-send-chat").disabled) {
    sendChat(e.target.value);
    e.target.value = "";
  }
});

/* --------------------------------------------------------------------------
   10. 模型实验室（人话指标主标题 + 折叠高级 DPO 诊断）
   -------------------------------------------------------------------------- */
function translateLeakageCheck(rawText) {
  if (!rawText) return "未校验";
  if (String(rawText).startsWith("PASS")) {
    return "通过（训练 / 验证 / 测试集源笔记零重叠）";
  }
  return String(rawText);
}

async function loadEval() {
  const el = $("eval-content");
  let data;
  try {
    const res = await fetch("/api/eval");
    if (!res.ok) throw new Error(await readErrorDetail(res, "加载评测数据失败"));
    data = await res.json();
  } catch (err) {
    toast("模型实验室加载失败：" + err.message, "danger");
    return;
  }

  state.evalCache = data;
  const { report, dataset_stats, dpo_pairs } = data;
  if (!report) {
    el.innerHTML = `
      <div class="ds-card panel">
        <div class="ds-empty">
          <div class="ds-empty__title">尚未生成离线基准评测报告</div>
          <p class="ds-empty__text">在终端执行 <span class="mono">python training/eval_benchmark.py</span> 后即可在此查看微调前后对比。</p>
        </div>
      </div>`;
    return;
  }

  const pct = (v) => (v * 100).toFixed(1) + "%";
  const deltaText = (v) => `提升 ${(v >= 0 ? "+" : "") + (v * 100).toFixed(1)}%`;

  el.innerHTML = `
    <div class="eval-head">
      <div>
        <div class="eval-head__title">模型实验室 · 微调效果基准评测</div>
        <div class="eval-head__sub">
          在 ${report.test_set_size} 篇从未参与训练的独立读书笔记上，对比微调模型与原始基础模型的一次成卡质量（${esc(report.hardware)}）。
        </div>
      </div>
      <span class="ds-badge ds-badge--success">评测时间 ${esc(report.generated_at)}</span>
    </div>

    <div class="kpi-grid">
      <div class="ds-card kpi-card">
        <div class="kpi-label">卡片格式一次成功率</div>
        <div class="kpi-tech">Strict Raw JSON（无多余代码块包裹）</div>
        <div class="kpi-val">${pct(report.finetuned.raw_json_valid_rate)}</div>
        <div class="kpi-sub">基础模型 ${pct(report.base.raw_json_valid_rate)} <span class="delta-pos">${deltaText(report.delta.raw_json_valid_rate)}</span></div>
      </div>
      <div class="ds-card kpi-card">
        <div class="kpi-label">卡片字段完整合规率</div>
        <div class="kpi-tech">7 大必填结构校验（Pydantic Schema）</div>
        <div class="kpi-val">${pct(report.finetuned.schema_compliance_rate)}</div>
        <div class="kpi-sub">基础模型 ${pct(report.base.schema_compliance_rate)} <span class="delta-pos">${deltaText(report.delta.schema_compliance_rate)}</span></div>
      </div>
      <div class="ds-card kpi-card">
        <div class="kpi-label">6 大领域分类准确率</div>
        <div class="kpi-tech">自动归入正确学科主题</div>
        <div class="kpi-val">${pct(report.finetuned.domain_accuracy)}</div>
        <div class="kpi-sub">基础模型 ${pct(report.base.domain_accuracy)} <span class="delta-pos">${deltaText(report.delta.domain_accuracy)}</span></div>
      </div>
      <div class="ds-card kpi-card">
        <div class="kpi-label">本机离线整理速度</div>
        <div class="kpi-tech">零云端 API 调用费用</div>
        <div class="kpi-val">${report.finetuned.avg_latency_sec} <small>秒 / 篇</small></div>
        <div class="kpi-sub">吞吐率 ${report.finetuned.avg_tokens_per_sec} tok/s</div>
      </div>
    </div>

    <div class="ds-card panel">
      <div class="panel__head">
        <span class="panel__title">12 篇独立测试笔记逐条对比（点击任意行查看原始输出差异）</span>
        <span class="ds-badge">零后处理真实输出</span>
      </div>
      <div class="table-scroll">
        <table class="ds-table">
          <thead>
            <tr><th>#</th><th>测试笔记主题</th><th>标准领域</th><th>基础模型格式</th><th>微调模型格式</th><th>基础模型分类</th><th>微调模型分类</th><th>耗时</th></tr>
          </thead>
          <tbody>
            ${report.finetuned_cases
              .map((fc, i) => {
                const bc = report.base_cases[i];
                return `
                  <tr class="clickable-row" tabindex="0" aria-selected="${i === state.selectedCaseIdx}" data-idx="${i}">
                    <td>${fc.id}</td>
                    <td class="wrap" style="font-weight:var(--weight-medium);">${esc(fc.gold_title)}</td>
                    <td><span class="ds-badge">${esc(fc.gold_domain)}</span></td>
                    <td>${bc.raw_json_valid ? '<span class="ds-badge ds-badge--success">一次成功</span>' : '<span class="ds-badge ds-badge--danger">格式异常</span>'}</td>
                    <td>${fc.raw_json_valid ? '<span class="ds-badge ds-badge--success">一次成功</span>' : '<span class="ds-badge ds-badge--danger">格式异常</span>'}</td>
                    <td>${bc.domain_match ? '<span class="ds-badge ds-badge--success">准确</span>' : '<span class="ds-badge ds-badge--warning">偏差</span>'}</td>
                    <td>${fc.domain_match ? '<span class="ds-badge ds-badge--success">准确</span>' : '<span class="ds-badge ds-badge--warning">偏差</span>'}</td>
                    <td class="mono">${fc.latency_sec}s</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      <div id="case-diff-panel"></div>
    </div>

    <!-- Tier 3：高级训练数据与 DPO 偏好对折叠收纳 -->
    <details class="ds-card panel lab-disclosure">
      <summary>
        <span class="panel__title">高级训练诊断：数据集防泄露校验与二阶段偏好对齐样本（DPO）</span>
        <span class="ds-badge">已收集 ${dpo_pairs ? dpo_pairs.length : 0} 组纠偏样本 ▾</span>
      </summary>
      <div class="lab-disclosure__body">
        <div class="panel__desc">
          当模型在验证集上出现格式包裹错误、领域误判或引文忠实度不足时，训练管线会自动提取「标准卡片 vs 问题输出」配对样本，用于下一轮偏好对齐迭代。
        </div>
        ${
          dataset_stats
            ? `<div class="stat-row">
                 <span>独立源笔记 <b>${dataset_stats.unique_source_notes}</b> 篇</span>
                 <span>训练样本 <b>${dataset_stats.train_samples}</b> 条</span>
                 <span>验证样本 <b>${dataset_stats.valid_samples}</b> 条</span>
                 <span>独立测试集 <b>${dataset_stats.test_samples}</b> 条</span>
                 <span>数据集防泄露校验 <b style="color:var(--success);">${esc(translateLeakageCheck(dataset_stats.leakage_check))}</b></span>
               </div>`
            : ""
        }
      </div>
    </details>
  `;

  el.querySelectorAll(".clickable-row").forEach((tr) => {
    const open = () => renderCaseDiff(Number(tr.dataset.idx));
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
  });
  renderCaseDiff(state.selectedCaseIdx);
}

function renderCaseDiff(idx) {
  const report = state.evalCache?.report;
  if (!report) return;
  state.selectedCaseIdx = idx;
  document
    .querySelectorAll(".clickable-row")
    .forEach((tr) =>
      tr.setAttribute("aria-selected", String(Number(tr.dataset.idx) === idx))
    );
  const bc = report.base_cases[idx];
  const fc = report.finetuned_cases[idx];
  $("case-diff-panel").innerHTML = `
    <div class="diff-title">样本 #${fc.id} 原始输出对比 · 《${esc(fc.gold_title)}》（标准领域：${esc(fc.gold_domain)}）</div>
    <div class="diff-grid">
      <div>
        <div class="diff-col__label">通用基础模型 · ${bc.raw_json_valid ? "格式一次合规" : "含多余代码块或数组包裹"} · ${bc.latency_sec}s</div>
        <pre class="raw-pre">${esc(bc.raw_output || bc.raw_preview)}</pre>
      </div>
      <div>
        <div class="diff-col__label">本地微调模型 · ${fc.raw_json_valid ? "格式一次合规" : "格式异常"} · ${fc.latency_sec}s</div>
        <pre class="raw-pre">${esc(fc.raw_output || fc.raw_preview)}</pre>
      </div>
    </div>
  `;
}

/* --------------------------------------------------------------------------
   11. 启动初始化
   -------------------------------------------------------------------------- */
Promise.all([refreshStatus(), loadNotes()]).catch(() => {
  toast("无法连接本地服务，请确认后端已启动", "danger");
});
