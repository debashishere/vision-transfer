import { api } from "./api.js";

const state = {
  activeTab: "search",
  health: null,
  models: [],
  defaultModel: "openai/clip-vit-base-patch32",
  collections: [],
  activeCollectionId: localStorage.getItem("vt_active_collection") || "",
  demoAssets: { query_images: [], suggested_queries: [], suggested_training_pairs: [] },

  // Search
  searchMode: "text",
  selectedQueryFile: null,
  selectedQueryAssetUrl: null,
  selectedQueryAssetName: null,
  filterRows: [],

  // Catalog
  catalogOffset: 0,
  catalogLimit: 24,
  catalogQuery: "",
  queuedUploadFiles: [],

  // Active Learning
  alSamples: [],
  alPairs: [],
  alPollTimer: null,

  // Evaluation
  evalPollTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(message, type = "info") {
  const stack = $("toastStack");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

function getActiveCollection() {
  return state.collections.find((c) => c.collection_id === state.activeCollectionId) || null;
}

function setActiveCollection(collectionId) {
  state.activeCollectionId = collectionId || "";
  if (collectionId) {
    localStorage.setItem("vt_active_collection", collectionId);
  } else {
    localStorage.removeItem("vt_active_collection");
  }
  state.catalogOffset = 0;
  state.alSamples = [];
  renderHeaderCollectionState();
  updateModalityGuard();
  renderDemoBanner();
  if (state.activeTab === "catalog") loadCatalogItems();
  if (state.activeTab === "active-learning") refreshActiveLearningStatus();
  if (state.activeTab === "collections") renderCollectionsGrid();
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `tab-${tabName}`);
  });
  $("sidebarNav").classList.remove("open");

  if (tabName === "catalog") loadCatalogItems();
  if (tabName === "active-learning") refreshActiveLearningStatus();
  if (tabName === "collections") renderCollectionsGrid();
  if (tabName === "system") loadSystemDashboard();
}

// --- THEME ---
function initTheme() {
  const saved = localStorage.getItem("vt_theme") || "dark";
  applyTheme(saved);
  $("themeToggleBtn").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("vt_theme", theme);
  $("themeIconSun").classList.toggle("hidden", theme === "light");
  $("themeIconMoon").classList.toggle("hidden", theme === "dark");
}

// --- MODAL ---
function openModal({ title, bodyHtml, footerButtons = [] }) {
  $("modalTitle").textContent = title;
  $("modalBody").innerHTML = bodyHtml;
  const footer = $("modalFooter");
  footer.innerHTML = "";
  footerButtons.forEach((btnCfg) => {
    const btn = document.createElement("button");
    btn.className = `btn ${btnCfg.className || "btn-secondary"}`;
    btn.textContent = btnCfg.label;
    btn.type = "button";
    btn.addEventListener("click", () => btnCfg.onClick && btnCfg.onClick(btn));
    footer.appendChild(btn);
  });
  $("modalBackdrop").classList.remove("hidden");
}

function closeModal() {
  $("modalBackdrop").classList.add("hidden");
  $("modalBody").innerHTML = "";
  $("modalFooter").innerHTML = "";
}

// --- INITIAL DATA LOADING ---
async function refreshCoreState() {
  try {
    const [health, modelsRes, collsRes] = await Promise.all([
      api.getHealth(),
      api.listModels(),
      api.listCollections(),
    ]);
    state.health = health;
    state.models = modelsRes.models || [];
    state.defaultModel = modelsRes.default_embedding_model || state.defaultModel;
    state.collections = collsRes.collections || [];

    if (
      state.activeCollectionId &&
      !state.collections.some((c) => c.collection_id === state.activeCollectionId)
    ) {
      state.activeCollectionId = "";
    }
    if (!state.activeCollectionId && state.collections.length > 0) {
      const demoColl = state.collections.find((c) => c.collection_id === "demo_catalog");
      state.activeCollectionId = (demoColl || state.collections[0]).collection_id;
    }

    renderHealthPill();
    renderHeaderCollectionState();
    renderDemoBanner();
    populateSeedModelSelect();
    updateModalityGuard();
  } catch (err) {
    $("healthPill").className = "status-pill status-err";
    $("healthPillText").textContent = "Offline";
    toast(`Failed to connect to backend: ${err.message}`, "error");
  }
}

async function loadDemoAssets() {
  try {
    const data = await api.getDemoAssets();
    state.demoAssets = data;
    renderSuggestedQueries();
    renderSampleQueryImages();
  } catch {
    // Non-fatal
  }
}

function renderHealthPill() {
  const h = state.health;
  if (!h) return;
  const pill = $("healthPill");
  pill.className = "status-pill status-ok";
  const dev = String(h.device || "cpu").toUpperCase();
  $("healthPillText").textContent = `${dev} · ${h.items_indexed} items`;
}

function renderHeaderCollectionState() {
  const select = $("activeCollectionSelect");
  const current = state.activeCollectionId;
  if (state.collections.length === 0) {
    select.innerHTML = `<option value="">No collections</option>`;
  } else {
    select.innerHTML = state.collections
      .map(
        (c) =>
          `<option value="${escapeHtml(c.collection_id)}" ${
            c.collection_id === current ? "selected" : ""
          }>${escapeHtml(c.collection_id)} (${c.total_items})</option>`
      )
      .join("");
  }

  const coll = getActiveCollection();
  const metaWrap = $("activeCollectionMeta");
  if (!coll) {
    metaWrap.innerHTML = "";
    return;
  }
  const pills = [
    `<span class="badge">${escapeHtml(coll.embedding_model_id)} · ${coll.dimension}d</span>`,
    coll.supports_text
      ? `<span class="badge badge-success">Image + Text</span>`
      : `<span class="badge badge-warning">Image-Only</span>`,
  ];
  if (coll.has_adapter) {
    pills.push(`<span class="badge badge-accent">Adapter Ready</span>`);
  }
  if (coll.vision_enricher_id) {
    pills.push(`<span class="badge">Enricher: ${escapeHtml(coll.vision_enricher_id)}</span>`);
  }
  metaWrap.innerHTML = pills.join("");
}

function renderDemoBanner() {
  const coll = getActiveCollection();
  const show = state.collections.length === 0 || (coll && coll.total_items === 0);
  $("demoBanner").classList.toggle("hidden", !show);
}

function populateSeedModelSelect() {
  const sel = $("seedModelSelect");
  const embeddings = state.models.filter((m) => m.kind === "embedding");
  sel.innerHTML = embeddings
    .map(
      (m) =>
        `<option value="${escapeHtml(m.model_id)}" ${m.is_default ? "selected" : ""}>${escapeHtml(
          m.model_id
        )} (${m.dimension}d${m.supports_text ? "" : ", image-only"})</option>`
    )
    .join("");
}

// --- SEARCH PLAYGROUND ---
function updateModalityGuard() {
  const coll = getActiveCollection();
  const notice = $("modalityGuardNotice");
  const textBtn = $("searchModeTextBtn");
  const compareChip = $("compareAdapterChip");
  const compareToggle = $("compareAdapterToggle");

  if (coll && !coll.supports_text) {
    textBtn.disabled = true;
    notice.textContent = `Model '${coll.embedding_model_id}' is image-only; text queries are disabled by modality guard.`;
    notice.classList.remove("hidden");
    if (state.searchMode === "text") {
      setSearchMode("image");
    }
  } else {
    textBtn.disabled = false;
    notice.classList.add("hidden");
  }

  const hasAdapter = Boolean(coll && coll.has_adapter);
  compareChip.title = hasAdapter
    ? "Run base model and fine-tuned DomainAdapter side-by-side"
    : "Train a DomainAdapter in Active Learning first to compare before/after";
  compareToggle.disabled = !hasAdapter;
  if (!hasAdapter) compareToggle.checked = false;
}

function setSearchMode(mode) {
  state.searchMode = mode;
  $("searchModeTextBtn").classList.toggle("active", mode === "text");
  $("searchModeImageBtn").classList.toggle("active", mode === "image");
  $("textSearchArea").classList.toggle("hidden", mode !== "text");
  $("imageSearchArea").classList.toggle("hidden", mode !== "image");
}

function renderSuggestedQueries() {
  const container = $("suggestedQueryChips");
  const list = state.demoAssets.suggested_queries || [];
  container.innerHTML = list
    .map(
      (q, idx) =>
        `<button type="button" class="query-chip" data-qidx="${idx}">${escapeHtml(q.text)}${
          q.filter ? ` · <code>${escapeHtml(JSON.stringify(q.filter))}</code>` : ""
        }</button>`
    )
    .join("");
  container.querySelectorAll(".query-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = list[Number(btn.dataset.qidx)];
      if (!q) return;
      $("textQueryInput").value = q.text;
      if (q.filter) {
        $("rawFilterInput").value = JSON.stringify(q.filter);
        syncFilterRowsFromRaw();
        $("filterBuilderPanel").classList.remove("hidden");
      } else {
        clearFilters();
      }
      executeSearch();
    });
  });
}

function renderSampleQueryImages() {
  const grid = $("sampleQueryImagesGrid");
  const imgs = state.demoAssets.query_images || [];
  if (imgs.length === 0) {
    grid.innerHTML = `<div class="muted-xs">No built-in sample images found.</div>`;
    return;
  }
  grid.innerHTML = imgs
    .map(
      (img) =>
        `<button type="button" class="sample-thumb-btn ${
          state.selectedQueryAssetUrl === img.url ? "selected" : ""
        }" data-url="${escapeHtml(img.url)}" data-name="${escapeHtml(img.filename)}">
          <img src="${escapeHtml(img.url)}" alt="${escapeHtml(img.label)}" loading="lazy" />
          <span>${escapeHtml(img.label)}</span>
        </button>`
    )
    .join("");
  grid.querySelectorAll(".sample-thumb-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedQueryFile = null;
      state.selectedQueryAssetUrl = btn.dataset.url;
      state.selectedQueryAssetName = btn.dataset.name;
      $("searchImagePreview").src = btn.dataset.url;
      $("searchImageName").textContent = btn.dataset.name;
      $("searchImagePreviewWrap").classList.remove("hidden");
      $("searchDropPlaceholder").classList.add("hidden");
      renderSampleQueryImages();
    });
  });
}

function setSearchImageFile(file) {
  if (!file) return;
  state.selectedQueryFile = file;
  state.selectedQueryAssetUrl = null;
  state.selectedQueryAssetName = file.name;
  const reader = new FileReader();
  reader.onload = (e) => {
    $("searchImagePreview").src = e.target.result;
    $("searchImageName").textContent = file.name;
    $("searchImagePreviewWrap").classList.remove("hidden");
    $("searchDropPlaceholder").classList.add("hidden");
  };
  reader.readAsDataURL(file);
  renderSampleQueryImages();
}

function clearSearchImage() {
  state.selectedQueryFile = null;
  state.selectedQueryAssetUrl = null;
  state.selectedQueryAssetName = null;
  $("searchImageFileInput").value = "";
  $("searchImagePreviewWrap").classList.add("hidden");
  $("searchDropPlaceholder").classList.remove("hidden");
  renderSampleQueryImages();
}

// --- FILTER BUILDER ---
const FILTER_OPS = ["$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$contains"];

function parseSmartValue(raw) {
  const s = raw.trim();
  if (s === "true") return true;
  if (s === "false") return false;
  if (s !== "" && !Number.isNaN(Number(s))) return Number(s);
  if ((s.startsWith("[") && s.endsWith("]")) || (s.startsWith("{") && s.endsWith("}"))) {
    try {
      return JSON.parse(s);
    } catch {
      return raw;
    }
  }
  return raw;
}

function buildFilterFromRows() {
  const out = {};
  for (const row of state.filterRows) {
    const key = row.field.trim();
    if (!key || row.value.trim() === "") continue;
    let parsedVal = parseSmartValue(row.value);
    if (row.op === "$in" && !Array.isArray(parsedVal)) {
      parsedVal = row.value
        .split(",")
        .map((v) => parseSmartValue(v))
        .filter((v) => v !== "");
    }
    if (row.op === "$eq") {
      out[key] = parsedVal;
    } else {
      out[key] = { ...(typeof out[key] === "object" && out[key] ? out[key] : {}), [row.op]: parsedVal };
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function renderFilterRows() {
  const container = $("filterRowsContainer");
  if (state.filterRows.length === 0) {
    container.innerHTML = `<div class="muted-xs">No filter conditions. Click "+ Add Condition" or enter raw JSON below.</div>`;
  } else {
    container.innerHTML = state.filterRows
      .map(
        (row, idx) => `
        <div class="filter-row" data-idx="${idx}">
          <input type="text" class="input input-sm filter-field" placeholder="field (e.g. category, price)" value="${escapeHtml(
            row.field
          )}" />
          <select class="input input-sm filter-op">
            ${FILTER_OPS.map(
              (op) => `<option value="${op}" ${row.op === op ? "selected" : ""}>${op}</option>`
            ).join("")}
          </select>
          <input type="text" class="input input-sm filter-val" placeholder="value (e.g. footwear or 140)" value="${escapeHtml(
            row.value
          )}" />
          <button type="button" class="icon-btn remove-filter-btn" title="Remove">×</button>
        </div>`
      )
      .join("");

    container.querySelectorAll(".filter-row").forEach((el) => {
      const idx = Number(el.dataset.idx);
      el.querySelector(".filter-field").addEventListener("input", (e) => {
        state.filterRows[idx].field = e.target.value;
        syncRawFromFilterRows();
      });
      el.querySelector(".filter-op").addEventListener("change", (e) => {
        state.filterRows[idx].op = e.target.value;
        syncRawFromFilterRows();
      });
      el.querySelector(".filter-val").addEventListener("input", (e) => {
        state.filterRows[idx].value = e.target.value;
        syncRawFromFilterRows();
      });
      el.querySelector(".remove-filter-btn").addEventListener("click", () => {
        state.filterRows.splice(idx, 1);
        renderFilterRows();
        syncRawFromFilterRows();
      });
    });
  }
  updateFilterBadge();
}

function syncRawFromFilterRows() {
  const built = buildFilterFromRows();
  $("rawFilterInput").value = built ? JSON.stringify(built) : "";
  updateFilterBadge();
}

function syncFilterRowsFromRaw() {
  const raw = $("rawFilterInput").value.trim();
  if (!raw) {
    state.filterRows = [];
    renderFilterRows();
    return;
  }
  try {
    const obj = JSON.parse(raw);
    const rows = [];
    if (obj && typeof obj === "object" && !Array.isArray(obj)) {
      for (const [field, cond] of Object.entries(obj)) {
        if (cond && typeof cond === "object" && !Array.isArray(cond)) {
          for (const [op, val] of Object.entries(cond)) {
            rows.push({
              field,
              op: FILTER_OPS.includes(op) ? op : "$eq",
              value: Array.isArray(val) ? val.join(", ") : String(val),
            });
          }
        } else {
          rows.push({ field, op: "$eq", value: String(cond) });
        }
      }
      state.filterRows = rows;
      renderFilterRows();
    }
  } catch {
    // Allow partial typing in raw JSON input
  }
  updateFilterBadge();
}

function updateFilterBadge() {
  const raw = $("rawFilterInput").value.trim();
  const badge = $("activeFilterCountBadge");
  if (!raw) {
    badge.classList.add("hidden");
    return;
  }
  try {
    const parsed = JSON.parse(raw);
    const count = Object.keys(parsed || {}).length;
    badge.textContent = String(count);
    badge.classList.toggle("hidden", count === 0);
  } catch {
    badge.textContent = "!";
    badge.classList.remove("hidden");
  }
}

function clearFilters() {
  state.filterRows = [];
  $("rawFilterInput").value = "";
  renderFilterRows();
}

function getEffectiveFilter() {
  const raw = $("rawFilterInput").value.trim();
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Filter must be a JSON object.");
    }
    return parsed;
  } catch (err) {
    throw new Error(`Invalid filter JSON: ${err.message}`);
  }
}

async function resolveSearchImageBlob() {
  if (state.selectedQueryFile) {
    return { blob: state.selectedQueryFile, filename: state.selectedQueryFile.name };
  }
  if (state.selectedQueryAssetUrl) {
    const resp = await fetch(state.selectedQueryAssetUrl);
    if (!resp.ok) throw new Error("Failed to load sample query image.");
    const blob = await resp.blob();
    return { blob, filename: state.selectedQueryAssetName || "sample.png" };
  }
  return null;
}

async function executeSearch() {
  const coll = getActiveCollection();
  if (!coll) {
    toast("Create or seed a collection first.", "error");
    return;
  }

  let filter = null;
  try {
    filter = getEffectiveFilter();
  } catch (err) {
    toast(err.message, "error");
    return;
  }

  const top_k = Math.max(1, Math.min(50, Number($("searchTopK").value) || 6));
  const group_by = $("searchGroupBy").checked;
  const use_adapter = $("searchUseAdapter").checked;
  const compareMode = $("compareAdapterToggle").checked && coll.has_adapter;

  const btn = state.searchMode === "text" ? $("runTextSearchBtn") : $("runImageSearchBtn");
  const prevLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Searching...";

  try {
    const runSingle = async (adapterFlag) => {
      if (state.searchMode === "text") {
        const query_text = $("textQueryInput").value.trim();
        if (!query_text) throw new Error("Enter a natural language query.");
        return api.searchText(coll.collection_id, {
          query_text,
          top_k,
          group_by,
          filter,
          use_adapter: adapterFlag,
        });
      } else {
        const pastedImageUrl = $("searchImageUrlInput").value.trim();
        const imgPayload = await resolveSearchImageBlob();
        if (imgPayload) {
          return api.searchImage(coll.collection_id, {
            fileBlob: imgPayload.blob,
            filename: imgPayload.filename,
            top_k,
            group_by,
            filter,
            use_adapter: adapterFlag,
          });
        }
        if (pastedImageUrl) {
          return api.searchImageUrl(coll.collection_id, {
            image_url: pastedImageUrl,
            top_k,
            group_by,
            filter,
            use_adapter: adapterFlag,
          });
        }
        throw new Error("Drop a query image, select a sample image, or paste an image URL.");
      }
    };

    if (compareMode) {
      const [baseRes, adaptedRes] = await Promise.all([runSingle(false), runSingle(true)]);
      renderComparisonResults(baseRes, adaptedRes);
    } else {
      const res = await runSingle(use_adapter);
      renderSingleSearchResults(res);
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = prevLabel;
  }
}

function renderResultCard(item, rank, collectionId) {
  const score = Number(item.similarity_score || 0);
  const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
  const imgUrl = api.itemImageUrl(collectionId, item.item_id);
  const metaEntries = Object.entries(item.metadata || {}).slice(0, 5);

  const card = document.createElement("div");
  card.className = "item-card";
  card.innerHTML = `
    <div class="item-thumb-wrap">
      <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.item_id)}" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.classList.remove('hidden');" />
      <div class="muted-xs hidden">No Preview</div>
      <span class="rank-pill">#${rank}</span>
      <span class="score-pill">${score.toFixed(4)}</span>
    </div>
    <div class="item-card-body">
      <div class="item-id-title">${escapeHtml(item.item_id)}</div>
      <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
      ${
        item.group_id
          ? `<div class="muted-xs">Group: <code>${escapeHtml(item.group_id)}</code></div>`
          : ""
      }
      <div class="meta-chips">
        ${metaEntries
          .map(
            ([k, v]) =>
              `<span class="meta-chip" title="${escapeHtml(k)}: ${escapeHtml(JSON.stringify(v))}">${escapeHtml(
                k
              )}: ${escapeHtml(typeof v === "object" ? JSON.stringify(v) : v)}</span>`
          )
          .join("")}
      </div>
      <div class="item-card-actions">
        <button type="button" class="btn btn-ghost btn-xs inspect-item-btn">Inspect</button>
        <button type="button" class="btn btn-secondary btn-xs similar-item-btn">Find Similar</button>
      </div>
    </div>
  `;

  card.querySelector(".item-thumb-wrap").addEventListener("click", () => showItemDetailModal(collectionId, item));
  card.querySelector(".inspect-item-btn").addEventListener("click", () => showItemDetailModal(collectionId, item));
  card.querySelector(".similar-item-btn").addEventListener("click", () => searchSimilarToItem(collectionId, item.item_id));
  return card;
}

function renderSingleSearchResults(res) {
  $("searchEmptyPrompt").classList.add("hidden");
  const container = $("searchResultsContainer");
  container.innerHTML = "";

  const header = document.createElement("div");
  header.className = "results-header-bar";
  header.innerHTML = `
    <div class="control-group">
      <strong>${res.total_results} result${res.total_results === 1 ? "" : "s"}</strong>
      <span class="badge">${escapeHtml(res.query_modality)} query</span>
      <span class="badge ${res.adapter_used ? "badge-accent" : ""}">${
    res.adapter_used ? `Adapter: ${escapeHtml(res.adapter_version)}` : "Base Model"
  }</span>
      <span class="badge badge-success">${res.latency_ms ?? "–"} ms</span>
    </div>
  `;
  container.appendChild(header);

  if (!res.results || res.results.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-inline";
    empty.textContent = "No items matched your query and filter criteria.";
    container.appendChild(empty);
    return;
  }

  const grid = document.createElement("div");
  grid.className = "results-grid";
  res.results.forEach((item, idx) => {
    grid.appendChild(renderResultCard(item, idx + 1, res.collection_id));
  });
  container.appendChild(grid);
}

function renderComparisonResults(baseRes, adaptedRes) {
  $("searchEmptyPrompt").classList.add("hidden");
  const container = $("searchResultsContainer");
  container.innerHTML = "";

  const cols = document.createElement("div");
  cols.className = "compare-columns";

  const makeCol = (title, badgeText, badgeCls, data) => {
    const col = document.createElement("div");
    col.innerHTML = `
      <div class="compare-column-header">
        <strong>${escapeHtml(title)}</strong>
        <span class="badge ${badgeCls}">${escapeHtml(badgeText)} · ${data.latency_ms ?? "–"} ms</span>
      </div>
    `;
    const grid = document.createElement("div");
    grid.className = "results-grid";
    if (!data.results || data.results.length === 0) {
      grid.innerHTML = `<div class="empty-inline">No matching results.</div>`;
    } else {
      data.results.forEach((item, idx) => {
        grid.appendChild(renderResultCard(item, idx + 1, data.collection_id));
      });
    }
    col.appendChild(grid);
    return col;
  };

  cols.appendChild(makeCol("Base Model (use_adapter=false)", "Frozen Weights", "", baseRes));
  cols.appendChild(
    makeCol(
      "DomainAdapter Active (use_adapter=true)",
      adaptedRes.adapter_version || "adapted",
      "badge-accent",
      adaptedRes
    )
  );
  container.appendChild(cols);
}

function searchSimilarToItem(collectionId, itemId) {
  switchTab("search");
  setSearchMode("image");
  const url = api.itemImageUrl(collectionId, itemId);
  state.selectedQueryFile = null;
  state.selectedQueryAssetUrl = url;
  state.selectedQueryAssetName = `${itemId}.webp`;
  $("searchImagePreview").src = url;
  $("searchImageName").textContent = state.selectedQueryAssetName;
  $("searchImagePreviewWrap").classList.remove("hidden");
  $("searchDropPlaceholder").classList.add("hidden");
  executeSearch();
}

function showItemDetailModal(collectionId, item) {
  const imgUrl = api.itemImageUrl(collectionId, item.item_id);
  openModal({
    title: `Item: ${item.item_id}`,
    bodyHtml: `
      <div style="display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap;">
        <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.item_id)}" style="width:140px; height:140px; object-fit:contain; background:var(--bg-elevated); border-radius:10px; padding:6px;" onerror="this.style.display='none'" />
        <div style="flex:1; min-width:200px;">
          <div class="muted-xs">Collection</div>
          <div style="font-weight:600; margin-bottom:8px;">${escapeHtml(collectionId)}</div>
          <div class="muted-xs">Group ID</div>
          <div style="font-weight:600; margin-bottom:8px;">${escapeHtml(item.group_id || "—")}</div>
          ${
            item.similarity_score !== undefined
              ? `<div class="muted-xs">Cosine Similarity</div><div style="font-weight:600;">${item.similarity_score}</div>`
              : ""
          }
        </div>
      </div>
      <div class="muted-xs">Item Metadata (including any Vision Enricher fields)</div>
      <pre class="mono" style="background:var(--bg-elevated); padding:12px; border-radius:8px; overflow:auto; margin:0;">${escapeHtml(
        JSON.stringify(item.metadata || {}, null, 2)
      )}</pre>
    `,
    footerButtons: [
      {
        label: "Send to Active Learning",
        className: "btn-secondary",
        onClick: () => {
          closeModal();
          addPairToQueue(item.item_id, "");
          switchTab("active-learning");
        },
      },
      {
        label: "Find Similar",
        className: "btn-primary",
        onClick: () => {
          closeModal();
          searchSimilarToItem(collectionId, item.item_id);
        },
      },
    ],
  });
}

// --- CATALOG & INGESTION ---
async function loadCatalogItems() {
  const coll = getActiveCollection();
  const grid = $("catalogGrid");
  if (!coll) {
    grid.innerHTML = `<div class="empty-inline">Select or create a collection to view items.</div>`;
    $("catalogCountLabel").textContent = "0 items";
    return;
  }

  try {
    const res = await api.listItems(coll.collection_id, {
      limit: state.catalogLimit,
      offset: state.catalogOffset,
      q: state.catalogQuery,
    });
    const total = res.total || 0;
    const pageNum = Math.floor(state.catalogOffset / state.catalogLimit) + 1;
    const totalPages = Math.max(1, Math.ceil(total / state.catalogLimit));
    $("catalogCountLabel").textContent = `${total} item${total === 1 ? "" : "s"}`;
    $("catalogPageLabel").textContent = `Page ${pageNum} / ${totalPages}`;
    $("catalogPrevBtn").disabled = state.catalogOffset <= 0;
    $("catalogNextBtn").disabled = state.catalogOffset + state.catalogLimit >= total;

    grid.innerHTML = "";
    if (!res.items || res.items.length === 0) {
      grid.innerHTML = `<div class="empty-inline">No items in this collection yet. Use "+ Ingest Items" or "Demo Setup".</div>`;
      return;
    }

    res.items.forEach((item) => {
      const imgUrl = api.itemImageUrl(coll.collection_id, item.item_id);
      const metaEntries = Object.entries(item.metadata || {}).slice(0, 4);
      const card = document.createElement("div");
      card.className = "item-card";
      card.innerHTML = `
        <div class="item-thumb-wrap">
          <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.item_id)}" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.classList.remove('hidden');" />
          <div class="muted-xs hidden">No Preview</div>
        </div>
        <div class="item-card-body">
          <div class="item-id-title">${escapeHtml(item.item_id)}</div>
          ${
            item.group_id
              ? `<div class="muted-xs">Group: <code>${escapeHtml(item.group_id)}</code></div>`
              : ""
          }
          <div class="meta-chips">
            ${metaEntries
              .map(
                ([k, v]) =>
                  `<span class="meta-chip">${escapeHtml(k)}: ${escapeHtml(
                    typeof v === "object" ? JSON.stringify(v) : v
                  )}</span>`
              )
              .join("")}
          </div>
          <div class="item-card-actions">
            <button type="button" class="btn btn-ghost btn-xs cat-inspect-btn">Inspect</button>
            <button type="button" class="btn btn-secondary btn-xs cat-similar-btn">Find Similar</button>
          </div>
        </div>
      `;
      card.querySelector(".item-thumb-wrap").addEventListener("click", () => showItemDetailModal(coll.collection_id, item));
      card.querySelector(".cat-inspect-btn").addEventListener("click", () => showItemDetailModal(coll.collection_id, item));
      card.querySelector(".cat-similar-btn").addEventListener("click", () => searchSimilarToItem(coll.collection_id, item.item_id));
      grid.appendChild(card);
    });
  } catch (err) {
    grid.innerHTML = `<div class="inline-alert danger">${escapeHtml(err.message)}</div>`;
  }
}

function addUploadFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  files.forEach((file) => {
    const baseName = file.name.replace(/\.[^/.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "_");
    const uniqueSuffix = Math.random().toString(36).slice(2, 6);
    state.queuedUploadFiles.push({
      file,
      item_id: `${baseName || "item"}_${uniqueSuffix}`,
      previewUrl: URL.createObjectURL(file),
    });
  });
  renderQueuedUploadFiles();
}

function renderQueuedUploadFiles() {
  const list = $("queuedUploadFilesList");
  const submitBtn = $("submitUploadIngestBtn");
  submitBtn.disabled = state.queuedUploadFiles.length === 0;
  if (state.queuedUploadFiles.length === 0) {
    list.innerHTML = "";
    return;
  }
  list.innerHTML = state.queuedUploadFiles
    .map(
      (entry, idx) => `
      <div class="queued-file-row" data-idx="${idx}">
        <img src="${escapeHtml(entry.previewUrl)}" alt="${escapeHtml(entry.file.name)}" />
        <span class="muted-xs">${escapeHtml(entry.file.name)} (${Math.round(entry.file.size / 1024)} KB)</span>
        <input type="text" class="input input-sm queued-item-id" value="${escapeHtml(entry.item_id)}" placeholder="item_id" />
        <button type="button" class="icon-btn remove-queued-btn" title="Remove">×</button>
      </div>`
    )
    .join("");
  list.querySelectorAll(".queued-file-row").forEach((row) => {
    const idx = Number(row.dataset.idx);
    row.querySelector(".queued-item-id").addEventListener("input", (e) => {
      state.queuedUploadFiles[idx].item_id = e.target.value;
    });
    row.querySelector(".remove-queued-btn").addEventListener("click", () => {
      state.queuedUploadFiles.splice(idx, 1);
      renderQueuedUploadFiles();
    });
  });
}

async function submitUploadIngest() {
  const coll = getActiveCollection();
  if (!coll) return toast("Select a collection first.", "error");
  if (state.queuedUploadFiles.length === 0) return;

  const fd = new FormData();
  const itemIds = [];
  for (const entry of state.queuedUploadFiles) {
    if (!entry.item_id.trim()) return toast("All files require an item_id.", "error");
    fd.append("files", entry.file, entry.file.name);
    itemIds.push(entry.item_id.trim());
  }
  fd.append("item_ids", JSON.stringify(itemIds));

  const grp = $("uploadGroupIdInput").value.trim();
  if (grp) fd.append("group_id", grp);

  const rawMeta = $("uploadMetadataInput").value.trim();
  if (rawMeta) {
    try {
      JSON.parse(rawMeta);
    } catch (err) {
      return toast(`Invalid metadata JSON: ${err.message}`, "error");
    }
    fd.append("metadata", rawMeta);
  }

  const btn = $("submitUploadIngestBtn");
  btn.disabled = true;
  btn.textContent = "Uploading & Indexing...";
  try {
    const res = await api.uploadItemsForm(coll.collection_id, fd);
    showIngestSummary(res);
    state.queuedUploadFiles = [];
    renderQueuedUploadFiles();
    await refreshCoreState();
    await loadCatalogItems();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = state.queuedUploadFiles.length === 0;
    btn.textContent = "Upload & Index";
  }
}

function parseLinksClient(rawText) {
  const links = [];
  const seen = new Set();
  for (const line of String(rawText || "").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (/^data:image\//i.test(trimmed)) {
      if (!seen.has(trimmed)) {
        seen.add(trimmed);
        links.push(trimmed);
      }
    } else {
      for (const token of trimmed.split(/[\s,]+/)) {
        const clean = token.trim();
        if (clean && !seen.has(clean)) {
          seen.add(clean);
          links.push(clean);
        }
      }
    }
  }
  return links;
}

function updateLinksPreview() {
  const links = parseLinksClient($("pasteLinksTextarea").value);
  $("linksCountBadge").textContent = `${links.length} link${links.length === 1 ? "" : "s"}`;
  $("submitLinksIngestBtn").disabled = links.length === 0;
}

function setIngestMode(mode) {
  $("ingestTabLinksBtn").classList.toggle("active", mode === "links");
  $("ingestTabUploadBtn").classList.toggle("active", mode === "upload");
  $("ingestTabUrlBtn").classList.toggle("active", mode === "json");
  $("ingestLinksArea").classList.toggle("hidden", mode !== "links");
  $("ingestUploadArea").classList.toggle("hidden", mode !== "upload");
  $("ingestUrlArea").classList.toggle("hidden", mode !== "json");
}

async function submitLinksIngest() {
  const coll = getActiveCollection();
  if (!coll) return toast("Select or create a collection first.", "error");
  const links = parseLinksClient($("pasteLinksTextarea").value);
  if (links.length === 0) return toast("Paste at least one image or web link.", "error");

  const group_id = $("linksGroupIdInput").value.trim() || undefined;
  const rawMeta = $("linksMetadataInput").value.trim();
  let metadata = undefined;
  if (rawMeta) {
    if (rawMeta.startsWith("{")) {
      try {
        metadata = JSON.parse(rawMeta);
      } catch (err) {
        return toast(`Invalid metadata JSON: ${err.message}`, "error");
      }
    } else {
      metadata = { category: rawMeta };
    }
  }

  const btn = $("submitLinksIngestBtn");
  btn.disabled = true;
  btn.textContent = `Fetching ${links.length} link(s)...`;
  try {
    const res = await api.ingestFromLinks(coll.collection_id, {
      links,
      group_id,
      metadata,
    });
    showIngestSummary(res);
    if (res.ingested_count > 0 && (!res.failed_items || res.failed_items.length === 0)) {
      $("pasteLinksTextarea").value = "";
      updateLinksPreview();
    }
    await refreshCoreState();
    await loadCatalogItems();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    updateLinksPreview();
    btn.textContent = "Fetch & Index Links";
  }
}

async function submitBatchUrlIngest() {
  const coll = getActiveCollection();
  if (!coll) return toast("Select a collection first.", "error");
  let items;
  try {
    items = JSON.parse($("batchIngestJsonInput").value);
    if (!Array.isArray(items) || items.length === 0) {
      throw new Error("Payload must be a non-empty JSON array of items.");
    }
  } catch (err) {
    return toast(`Invalid JSON: ${err.message}`, "error");
  }

  const btn = $("submitUrlIngestBtn");
  btn.disabled = true;
  btn.textContent = "Ingesting...";
  try {
    const res = await api.ingestItemsJson(coll.collection_id, items);
    showIngestSummary(res);
    await refreshCoreState();
    await loadCatalogItems();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ingest Batch";
  }
}

function showIngestSummary(res) {
  const banner = $("ingestResultBanner");
  banner.className = "inline-alert " + (res.failed_items && res.failed_items.length > 0 ? "warning" : "success");
  const warnText =
    res.warnings && res.warnings.length > 0
      ? ` · ${res.warnings.length} enricher warning(s)`
      : "";
  const failText =
    res.failed_items && res.failed_items.length > 0
      ? ` · ${res.failed_items.length} failed (${res.failed_items.map((f) => `${f.item_id}: ${f.error}`).join("; ")})`
      : "";
  banner.textContent = `Ingested ${res.ingested_count} item(s). Collection total: ${res.total_items}${warnText}${failText}.`;
  banner.classList.remove("hidden");
  toast(`Ingested ${res.ingested_count} item(s)`, "success");
}

// --- ACTIVE LEARNING STUDIO ---
async function runUncertaintySampling() {
  const coll = getActiveCollection();
  if (!coll) return toast("Select a collection first.", "error");

  const sample_size = Number($("alSampleSize").value) || 6;
  const k_clusters = Number($("alKClusters").value) || 4;
  const btn = $("runAlSampleBtn");
  btn.disabled = true;
  btn.textContent = "Clustering...";
  try {
    const res = await api.sampleUncertainty(coll.collection_id, { sample_size, k_clusters });
    state.alSamples = res.samples || [];
    renderAlSamples(coll.collection_id);
    toast(`Sampled ${state.alSamples.length} boundary item(s)`, "success");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Sample Boundary Items";
  }
}

function renderAlSamples(collectionId) {
  const list = $("alSamplesList");
  if (state.alSamples.length === 0) {
    list.innerHTML = `<div class="empty-inline">No samples returned. Make sure the collection has indexed items.</div>`;
    return;
  }
  list.innerHTML = "";
  state.alSamples.forEach((sample) => {
    const row = document.createElement("div");
    row.className = "al-sample-row";
    const imgUrl = api.itemImageUrl(collectionId, sample.item_id);
    const metaDesc = [sample.metadata?.color, sample.metadata?.shape, sample.metadata?.category]
      .filter(Boolean)
      .join(" ");
    row.innerHTML = `
      <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(sample.item_id)}" onerror="this.style.display='none'" />
      <div class="al-sample-info">
        <div style="font-weight:600; font-size:13px;">${escapeHtml(sample.item_id)}</div>
        <div class="muted-xs">Distance to centroid: <strong>${sample.distance_to_centroid}</strong>${
      metaDesc ? ` · ${escapeHtml(metaDesc)}` : ""
    }</div>
      </div>
      <button type="button" class="btn btn-secondary btn-xs">+ Annotate</button>
    `;
    row.querySelector("button").addEventListener("click", () => {
      addPairToQueue(sample.item_id, metaDesc || "");
    });
    list.appendChild(row);
  });
}

function addPairToQueue(item_id, text) {
  if (!item_id) return;
  const existing = state.alPairs.find((p) => p.item_id === item_id);
  if (existing) {
    if (text && !existing.text) existing.text = text;
  } else {
    state.alPairs.push({ item_id, text: text || "" });
  }
  renderAlPairsQueue();
}

function renderAlPairsQueue() {
  const queue = $("alPairsQueue");
  $("startFineTuneBtn").disabled = state.alPairs.filter((p) => p.item_id && p.text.trim()).length === 0;
  if (state.alPairs.length === 0) {
    queue.innerHTML = `<div class="empty-inline">Click "+ Annotate" on sampled items or add pairs above.</div>`;
    return;
  }
  queue.innerHTML = state.alPairs
    .map(
      (pair, idx) => `
      <div class="al-pair-row" data-idx="${idx}">
        <code style="min-width:130px; max-width:180px; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(
          pair.item_id
        )}</code>
        <input type="text" class="input input-sm pair-text-input flex-1" value="${escapeHtml(
          pair.text
        )}" placeholder="Enter descriptive training text..." />
        <button type="button" class="icon-btn remove-pair-btn" title="Remove">×</button>
      </div>`
    )
    .join("");
  queue.querySelectorAll(".al-pair-row").forEach((row) => {
    const idx = Number(row.dataset.idx);
    row.querySelector(".pair-text-input").addEventListener("input", (e) => {
      state.alPairs[idx].text = e.target.value;
      $("startFineTuneBtn").disabled =
        state.alPairs.filter((p) => p.item_id && p.text.trim()).length === 0;
    });
    row.querySelector(".remove-pair-btn").addEventListener("click", () => {
      state.alPairs.splice(idx, 1);
      renderAlPairsQueue();
    });
  });
}

async function startFineTuning() {
  const coll = getActiveCollection();
  if (!coll) return toast("Select a collection first.", "error");
  const training_pairs = state.alPairs
    .map((p) => ({ item_id: p.item_id.trim(), text: p.text.trim() }))
    .filter((p) => p.item_id && p.text);
  if (training_pairs.length === 0) return toast("Add at least one complete (item_id, text) pair.", "error");

  const epochs = Number($("alEpochs").value) || 15;
  const learning_rate = Number($("alLr").value) || 0.01;
  try {
    await api.startFineTune(coll.collection_id, { training_pairs, epochs, learning_rate });
    toast("Adapter fine-tuning scheduled in background", "success");
    pollActiveLearningStatus(coll.collection_id);
  } catch (err) {
    toast(err.message, "error");
  }
}

async function refreshActiveLearningStatus() {
  const coll = getActiveCollection();
  const box = $("alStatusBox");
  const badgeWrap = $("alAdapterBadgeWrap");
  if (!coll) {
    box.innerHTML = `<div class="muted-xs">Select a collection to inspect adapter status.</div>`;
    badgeWrap.innerHTML = "";
    return;
  }
  try {
    const st = await api.getActiveLearningStatus(coll.collection_id);
    badgeWrap.innerHTML = st.has_adapter
      ? `<span class="badge badge-accent">Adapter Ready (${escapeHtml(st.adapter_version)})</span>`
      : `<span class="badge">No Adapter Trained Yet</span>`;
    $("jumpToCompareBtn").classList.toggle("hidden", !st.has_adapter);

    const lossStr =
      st.initial_loss !== null && st.final_loss !== null
        ? ` · Loss: ${st.initial_loss} → <strong>${st.final_loss}</strong>`
        : "";
    const statusCls =
      st.status === "completed"
        ? "badge-success"
        : st.status === "failed"
        ? "badge-danger"
        : st.status === "running"
        ? "badge-warning"
        : "";
    box.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <div>Job Status: <span class="badge ${statusCls}">${escapeHtml(st.status)}</span>${lossStr}</div>
        <div class="muted-xs">${st.pairs_used ? `${st.pairs_used} pairs trained` : ""}${
      st.duration_ms ? ` · ${st.duration_ms} ms` : ""
    }</div>
      </div>
      ${st.error ? `<div class="inline-alert danger" style="margin-top:8px;">${escapeHtml(st.error)}</div>` : ""}
    `;

    if (st.status === "completed") {
      await refreshCoreState();
    }
    return st;
  } catch (err) {
    box.innerHTML = `<div class="inline-alert danger">${escapeHtml(err.message)}</div>`;
    return null;
  }
}

function pollActiveLearningStatus(collectionId) {
  if (state.alPollTimer) clearInterval(state.alPollTimer);
  refreshActiveLearningStatus();
  state.alPollTimer = setInterval(async () => {
    const st = await refreshActiveLearningStatus();
    if (!st || st.status === "completed" || st.status === "failed" || st.collection_id !== collectionId) {
      clearInterval(state.alPollTimer);
      state.alPollTimer = null;
      if (st && st.status === "completed") {
        toast("DomainAdapter fine-tuning completed!", "success");
      }
    }
  }, 900);
}

// --- COLLECTIONS & DEMO SEEDER ---
function renderCollectionsGrid() {
  const grid = $("collectionsGrid");
  if (state.collections.length === 0) {
    grid.innerHTML = `<div class="empty-inline">No collections exist yet. Use the 1-Click Demo Seeder above or click "+ New Collection".</div>`;
    return;
  }
  grid.innerHTML = "";
  state.collections.forEach((coll) => {
    const isActive = coll.collection_id === state.activeCollectionId;
    const card = document.createElement("div");
    card.className = `card collection-card ${isActive ? "active-coll" : ""}`;
    card.innerHTML = `
      <div class="collection-card-top">
        <div>
          <div class="collection-card-title">${escapeHtml(coll.collection_id)}</div>
          <div class="muted-xs">${escapeHtml(coll.description || "No description")}</div>
        </div>
        <span class="badge ${isActive ? "badge-accent" : ""}">${coll.total_items} items</span>
      </div>
      <div class="meta-chips">
        <span class="meta-chip">${escapeHtml(coll.embedding_model_id)} (${coll.dimension}d)</span>
        <span class="meta-chip">${coll.supports_text ? "Image + Text" : "Image-Only"}</span>
        ${
          coll.has_adapter
            ? `<span class="badge badge-accent">Adapter: ${escapeHtml(coll.adapter_version)}</span>`
            : ""
        }
        ${
          coll.vision_enricher_id
            ? `<span class="meta-chip">Enricher: ${escapeHtml(coll.vision_enricher_id)}</span>`
            : ""
        }
      </div>
      <div class="collection-card-footer">
        <div class="btn-group">
          <button type="button" class="btn btn-secondary btn-xs select-coll-btn">${
            isActive ? "Selected" : "Use"
          }</button>
          <button type="button" class="btn btn-ghost btn-xs edit-coll-btn">Edit</button>
        </div>
        <button type="button" class="btn btn-danger btn-xs delete-coll-btn">Delete</button>
      </div>
    `;
    card.querySelector(".select-coll-btn").addEventListener("click", () => {
      setActiveCollection(coll.collection_id);
      renderCollectionsGrid();
      toast(`Active collection set to '${coll.collection_id}'`, "info");
    });
    card.querySelector(".edit-coll-btn").addEventListener("click", () => openEditCollectionModal(coll));
    card.querySelector(".delete-coll-btn").addEventListener("click", () => confirmDeleteCollection(coll.collection_id));
    grid.appendChild(card);
  });
}

function openCreateCollectionModal() {
  const embeddingModels = state.models.filter((m) => m.kind === "embedding");
  const enrichers = state.models.filter((m) => m.kind === "vision_enricher");
  openModal({
    title: "Create New Collection",
    bodyHtml: `
      <label class="field">
        <span class="field-label">Collection ID (alphanumeric, hyphens, underscores)</span>
        <input id="modalNewCollId" type="text" class="input" placeholder="e.g. footwear_prod_v1" />
      </label>
      <label class="field">
        <span class="field-label">Description</span>
        <input id="modalNewCollDesc" type="text" class="input" placeholder="e.g. Product catalog embeddings" />
      </label>
      <label class="field">
        <span class="field-label">Embedding Provider</span>
        <select id="modalNewCollModel" class="input">
          ${embeddingModels
            .map(
              (m) =>
                `<option value="${escapeHtml(m.model_id)}" ${m.is_default ? "selected" : ""}>${escapeHtml(
                  m.model_id
                )} (${m.dimension}d · ${m.supports_text ? "Image + Text" : "Image-Only"})</option>`
            )
            .join("")}
        </select>
      </label>
      <label class="field">
        <span class="field-label">Vision Enricher (optional, best-effort during ingestion)</span>
        <select id="modalNewCollEnricher" class="input">
          <option value="">None</option>
          ${enrichers
            .map(
              (e) =>
                `<option value="${escapeHtml(e.model_id)}" ${e.available === false ? "disabled" : ""}>${escapeHtml(
                  e.model_id
                )}${e.available === false ? " (unavailable)" : ""}</option>`
            )
            .join("")}
        </select>
      </label>
      <label class="field">
        <span class="field-label">Collection Metadata JSON (optional)</span>
        <input id="modalNewCollMeta" type="text" class="input mono" placeholder='{"owner": "search-team"}' />
      </label>
    `,
    footerButtons: [
      { label: "Cancel", className: "btn-ghost", onClick: closeModal },
      {
        label: "Create Collection",
        className: "btn-primary",
        onClick: async (btn) => {
          const collection_id = $("modalNewCollId").value.trim();
          if (!collection_id) return toast("collection_id is required.", "error");
          let metadata = undefined;
          const rawMeta = $("modalNewCollMeta").value.trim();
          if (rawMeta) {
            try {
              metadata = JSON.parse(rawMeta);
            } catch (e) {
              return toast(`Invalid metadata JSON: ${e.message}`, "error");
            }
          }
          btn.disabled = true;
          try {
            await api.createCollection({
              collection_id,
              description: $("modalNewCollDesc").value.trim() || undefined,
              embedding_model_id: $("modalNewCollModel").value || undefined,
              vision_enricher_id: $("modalNewCollEnricher").value || undefined,
              metadata,
            });
            closeModal();
            await refreshCoreState();
            setActiveCollection(collection_id);
            renderCollectionsGrid();
            toast(`Created collection '${collection_id}'`, "success");
          } catch (err) {
            toast(err.message, "error");
            btn.disabled = false;
          }
        },
      },
    ],
  });
}

function openEditCollectionModal(coll) {
  const embeddingModels = state.models.filter((m) => m.kind === "embedding");
  openModal({
    title: `Edit Collection: ${coll.collection_id}`,
    bodyHtml: `
      <label class="field">
        <span class="field-label">Description</span>
        <input id="modalEditCollDesc" type="text" class="input" value="${escapeHtml(coll.description || "")}" />
      </label>
      <label class="field">
        <span class="field-label">Embedding Model ${
          coll.total_items > 0 ? "(locked — 409 Conflict once items are indexed)" : "(rebindable while empty)"
        }</span>
        <select id="modalEditCollModel" class="input" ${coll.total_items > 0 ? "disabled" : ""}>
          ${embeddingModels
            .map(
              (m) =>
                `<option value="${escapeHtml(m.model_id)}" ${
                  m.model_id === coll.embedding_model_id ? "selected" : ""
                }>${escapeHtml(m.model_id)} (${m.dimension}d)</option>`
            )
            .join("")}
        </select>
      </label>
      <label class="field">
        <span class="field-label">Metadata JSON</span>
        <textarea id="modalEditCollMeta" rows="4" class="textarea mono">${escapeHtml(
          JSON.stringify(coll.metadata || {}, null, 2)
        )}</textarea>
      </label>
    `,
    footerButtons: [
      { label: "Cancel", className: "btn-ghost", onClick: closeModal },
      {
        label: "Save Changes",
        className: "btn-primary",
        onClick: async (btn) => {
          let metadata;
          try {
            metadata = JSON.parse($("modalEditCollMeta").value || "{}");
          } catch (e) {
            return toast(`Invalid JSON: ${e.message}`, "error");
          }
          btn.disabled = true;
          try {
            await api.updateCollection(coll.collection_id, {
              description: $("modalEditCollDesc").value,
              metadata,
              embedding_model_id:
                coll.total_items === 0 ? $("modalEditCollModel").value : undefined,
            });
            closeModal();
            await refreshCoreState();
            renderCollectionsGrid();
            toast("Collection updated", "success");
          } catch (err) {
            toast(err.message, "error");
            btn.disabled = false;
          }
        },
      },
    ],
  });
}

function confirmDeleteCollection(collectionId) {
  openModal({
    title: `Delete Collection '${collectionId}'?`,
    bodyHtml: `<p class="muted-sm">This permanently deletes the FAISS index, SQLite metadata store, thumbnails, and any trained adapter for <strong>${escapeHtml(
      collectionId
    )}</strong>.</p>`,
    footerButtons: [
      { label: "Cancel", className: "btn-ghost", onClick: closeModal },
      {
        label: "Delete Permanently",
        className: "btn-danger",
        onClick: async (btn) => {
          btn.disabled = true;
          try {
            await api.deleteCollection(collectionId);
            closeModal();
            await refreshCoreState();
            renderCollectionsGrid();
            toast(`Deleted '${collectionId}'`, "info");
          } catch (err) {
            toast(err.message, "error");
            btn.disabled = false;
          }
        },
      },
    ],
  });
}

async function triggerDemoSeed(customParams = null) {
  const params = customParams || {
    collection_id: $("seedCollectionIdInput").value.trim() || "demo_catalog",
    dataset: $("seedDatasetSelect").value || "representative",
    embedding_model_id: $("seedModelSelect").value || undefined,
    reset: $("seedResetCheckbox").checked,
  };

  const quickBtn = $("quickSeedBtn");
  const bannerBtn = $("bannerSeedBtn");
  const formBtn = $("runDemoSeedBtn");
  [quickBtn, bannerBtn, formBtn].forEach((b) => b && (b.disabled = true));
  toast("Seeding demo catalog and computing embeddings...", "info");

  try {
    const res = await api.seedDemo(params);
    await refreshCoreState();
    setActiveCollection(res.collection_id);
    if (res.suggested_training_pairs && res.suggested_training_pairs.length > 0 && state.alPairs.length === 0) {
      state.alPairs = res.suggested_training_pairs;
      renderAlPairsQueue();
    }
    toast(`Seeded '${res.collection_id}' with ${res.ingested_count} items!`, "success");
    if (state.activeTab === "collections") renderCollectionsGrid();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    [quickBtn, bannerBtn, formBtn].forEach((b) => b && (b.disabled = false));
  }
}

// --- SYSTEM, EVALUATION & TELEMETRY ---
async function loadSystemDashboard() {
  await refreshCoreState();
  renderSystemStatsAndModels();
  await Promise.all([refreshObservability(), refreshEvaluationStatus()]);
}

function renderSystemStatsAndModels() {
  const h = state.health || {};
  const loadedCount = state.models.filter((m) => m.loaded).length;
  $("systemStatsGrid").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">Compute Device</div>
      <div class="stat-value">${escapeHtml(String(h.device || "cpu").toUpperCase())}</div>
      <div class="stat-sub">Model ready: ${h.model_ready ? "Yes" : "Lazy / On-Demand"}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Collections</div>
      <div class="stat-value">${h.collections_count ?? 0}</div>
      <div class="stat-sub">FAISS + SQLite embedded</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Indexed Items</div>
      <div class="stat-value">${h.items_indexed ?? 0}</div>
      <div class="stat-sub">Across all namespaces</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Loaded Models</div>
      <div class="stat-value">${loadedCount} / ${state.models.length}</div>
      <div class="stat-sub">Bounded by LRU cap</div>
    </div>
  `;

  $("modelsTableBody").innerHTML = state.models
    .map(
      (m) => `
      <tr>
        <td><code>${escapeHtml(m.model_id)}</code> ${
        m.is_default ? `<span class="badge badge-accent">default</span>` : ""
      }</td>
        <td>${escapeHtml(m.kind)}</td>
        <td>${m.dimension ?? "—"}</td>
        <td>${
          m.kind === "embedding"
            ? m.supports_text
              ? `<span class="badge badge-success">Yes</span>`
              : `<span class="badge badge-warning">Image-Only</span>`
            : "—"
        }</td>
        <td>${
          m.loaded
            ? `<span class="badge badge-success">Loaded</span>`
            : `<span class="badge">Unloaded</span>`
        }</td>
        <td class="muted-xs">${
          m.available === false ? escapeHtml(m.unavailable_reason || "Unavailable") : "Ready"
        }</td>
      </tr>`
    )
    .join("");
}

async function refreshObservability() {
  try {
    const obs = await api.getObservabilitySummary(30);
    const pills = [];
    (obs.counters || []).slice(0, 6).forEach((c) => {
      const lbl = Object.values(c.labels || {}).filter(Boolean).join(":");
      pills.push(`<span class="badge">${escapeHtml(c.name.replace("vision_transfer_", ""))} (${escapeHtml(lbl)}): <strong>${c.value}</strong></span>`);
    });
    (obs.histograms || []).slice(0, 4).forEach((h) => {
      const lbl = Object.values(h.labels || {}).filter(Boolean).join(":");
      pills.push(`<span class="badge badge-accent">${escapeHtml(h.name.replace("vision_transfer_", ""))} (${escapeHtml(lbl)}): <strong>${h.avg_ms} ms avg</strong> (${h.count})</span>`);
    });
    $("obsMetricsSummary").innerHTML = pills.join("") || `<span class="muted-xs">No metric series recorded yet.</span>`;

    $("eventsTableBody").innerHTML =
      (obs.events || [])
        .map((ev) => {
          const { timestamp, event_name, collection_id, duration_ms, request_id, model_version, adapter_version, ...rest } = ev;
          return `
            <tr>
              <td class="mono muted-xs">${escapeHtml((timestamp || "").replace("T", " ").slice(0, 23))}</td>
              <td><code>${escapeHtml(event_name)}</code></td>
              <td>${escapeHtml(collection_id || "—")}</td>
              <td class="mono">${duration_ms ?? 0} ms</td>
              <td class="mono muted-xs" style="max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${escapeHtml(
                JSON.stringify(rest)
              )}">${escapeHtml(JSON.stringify(rest))}</td>
            </tr>`;
        })
        .join("") || `<tr><td colspan="5" class="muted-xs">No events recorded yet.</td></tr>`;
  } catch (err) {
    toast(err.message, "error");
  }
}

async function runEval(mode) {
  try {
    await api.runEvaluation({ mode, split: "test", use_adapter: false });
    toast(`Started ${mode} evaluation...`, "info");
    if (state.evalPollTimer) clearInterval(state.evalPollTimer);
    refreshEvaluationStatus();
    state.evalPollTimer = setInterval(async () => {
      const st = await refreshEvaluationStatus();
      if (!st || st.status === "completed" || st.status === "failed") {
        clearInterval(state.evalPollTimer);
        state.evalPollTimer = null;
      }
    }, 1000);
  } catch (err) {
    toast(err.message, "error");
  }
}

async function refreshEvaluationStatus() {
  try {
    const st = await api.getEvaluationStatus();
    const box = $("evaluationResultsBox");
    if (st.status === "idle") return st;
    if (st.status === "running") {
      box.innerHTML = `<div class="inline-alert warning">Running ${escapeHtml(st.mode)} evaluation...</div>`;
      return st;
    }
    if (st.status === "failed") {
      box.innerHTML = `<div class="inline-alert danger">Evaluation failed: ${escapeHtml(st.error)}</div>`;
      return st;
    }

    const res = st.result || {};
    const m = (res.evaluation && res.evaluation.metrics) || {};
    const gate = res.gate || null;
    const lat = m.latency_ms || {};
    const metricsList = [
      ["Recall@1", m.recall_at_1],
      ["Recall@5", m.recall_at_5],
      ["MRR", m.mrr],
      ["nDCG@5", m.ndcg_at_5],
      ["Group Recall@1", m.group_recall_at_1],
      ["Filter Correctness", m.filter_correctness],
      ["Hard Neg Pass", m.hard_negative_pass_rate],
      ["Latency p50", lat.p50 !== undefined ? `${lat.p50.toFixed(1)} ms` : "—"],
      ["Latency p95", lat.p95 !== undefined ? `${lat.p95.toFixed(1)} ms` : "—"],
    ];

    const gateHtml = gate
      ? `<div class="inline-alert ${gate.passed ? "success" : "danger"}" style="margin-bottom:10px;">
          CI Quality Gate: <strong>${gate.passed ? "PASSED" : "FAILED"}</strong>
          (${(gate.checks || []).map((c) => `${c.metric}: ${c.actual} >= ${c.threshold}`).join(" · ")})
        </div>`
      : `<div class="inline-alert success" style="margin-bottom:10px;">Representative Benchmark Completed (${escapeHtml(
          res.run_record?.dataset_version || "benchmark-v1"
        )})</div>`;

    box.innerHTML = `
      ${gateHtml}
      <div class="eval-metrics-grid">
        ${metricsList
          .map(
            ([label, val]) => `
            <div class="eval-metric-tile">
              <div class="muted-xs">${escapeHtml(label)}</div>
              <div style="font-size:17px; font-weight:700; margin-top:2px;">${escapeHtml(
                typeof val === "number" ? val.toFixed(4) : val ?? "—"
              )}</div>
            </div>`
          )
          .join("")}
      </div>
    `;
    return st;
  } catch {
    return null;
  }
}

function openIntegrationModal() {
  const collId = state.activeCollectionId || "demo_catalog";
  openModal({
    title: "REST API & MCP Agent Integration",
    bodyHtml: `
      <div class="muted-xs">REST Search Example (curl)</div>
      <pre class="mono" style="background:var(--bg-elevated); padding:10px; border-radius:8px; overflow:auto; margin:0;">curl -X POST http://127.0.0.1:8000/collections/${escapeHtml(
        collId
      )}/search \\
  -H "Content-Type: application/json" \\
  -d '{"query_text": "blue running shoe", "top_k": 5, "group_by": true}'</pre>
      <div class="muted-xs">MCP Stdio Server Command (for Claude / LLM Agents)</div>
      <pre class="mono" style="background:var(--bg-elevated); padding:10px; border-radius:8px; overflow:auto; margin:0;">./run.sh mcp</pre>
      <div class="muted-xs">Interactive Docs</div>
      <div style="display:flex; gap:10px;">
        <a href="/docs" target="_blank" class="btn btn-secondary btn-sm">Open Swagger /docs</a>
        <a href="/redoc" target="_blank" class="btn btn-secondary btn-sm">Open ReDoc /redoc</a>
      </div>
    `,
    footerButtons: [{ label: "Close", className: "btn-primary", onClick: closeModal }],
  });
}

// --- EVENT WIRING ---
function wireEvents() {
  // Navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $("mobileMenuBtn").addEventListener("click", () => $("sidebarNav").classList.toggle("open"));

  // Topbar
  $("activeCollectionSelect").addEventListener("change", (e) => setActiveCollection(e.target.value));
  $("quickSeedBtn").addEventListener("click", () =>
    triggerDemoSeed({ collection_id: "demo_catalog", dataset: "representative", reset: true })
  );
  $("bannerSeedBtn").addEventListener("click", () =>
    triggerDemoSeed({ collection_id: "demo_catalog", dataset: "representative", reset: true })
  );
  $("bannerCreateBtn").addEventListener("click", openCreateCollectionModal);
  $("openIntegrationModalBtn").addEventListener("click", openIntegrationModal);

  // Modal close
  $("modalCloseBtn").addEventListener("click", closeModal);
  $("modalBackdrop").addEventListener("click", (e) => {
    if (e.target === $("modalBackdrop")) closeModal();
  });

  // Search
  $("searchModeTextBtn").addEventListener("click", () => setSearchMode("text"));
  $("searchModeImageBtn").addEventListener("click", () => setSearchMode("image"));
  $("runTextSearchBtn").addEventListener("click", executeSearch);
  $("runImageSearchBtn").addEventListener("click", executeSearch);
  $("textQueryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") executeSearch();
  });

  $("browseSearchImageBtn").addEventListener("click", () => $("searchImageFileInput").click());
  $("searchImageFileInput").addEventListener("change", (e) => setSearchImageFile(e.target.files[0]));
  $("clearSearchImageBtn").addEventListener("click", clearSearchImage);

  const searchDrop = $("searchDropZone");
  searchDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    searchDrop.classList.add("drag-over");
  });
  searchDrop.addEventListener("dragleave", () => searchDrop.classList.remove("drag-over"));
  searchDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    searchDrop.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) setSearchImageFile(e.dataTransfer.files[0]);
  });

  $("toggleFiltersBtn").addEventListener("click", () => {
    $("filterBuilderPanel").classList.toggle("hidden");
  });
  $("addFilterRowBtn").addEventListener("click", () => {
    state.filterRows.push({ field: "", op: "$eq", value: "" });
    renderFilterRows();
  });
  $("clearFiltersBtn").addEventListener("click", clearFilters);
  $("rawFilterInput").addEventListener("input", syncFilterRowsFromRaw);

  $("searchImageUrlInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") executeSearch();
  });
  $("searchImageUrlInput").addEventListener("input", () => {
    if ($("searchImageUrlInput").value.trim()) {
      clearSearchImage();
    }
  });

  // Catalog & Ingest
  $("openPasteLinksBtn").addEventListener("click", () => {
    $("ingestPanel").classList.remove("hidden");
    setIngestMode("links");
    $("pasteLinksTextarea").focus();
  });
  $("toggleIngestDrawerBtn").addEventListener("click", () => {
    $("ingestPanel").classList.remove("hidden");
    setIngestMode("upload");
  });
  $("closeIngestPanelBtn").addEventListener("click", () => $("ingestPanel").classList.add("hidden"));
  $("ingestTabLinksBtn").addEventListener("click", () => setIngestMode("links"));
  $("ingestTabUploadBtn").addEventListener("click", () => setIngestMode("upload"));
  $("ingestTabUrlBtn").addEventListener("click", () => setIngestMode("json"));
  $("pasteLinksTextarea").addEventListener("input", updateLinksPreview);
  $("submitLinksIngestBtn").addEventListener("click", submitLinksIngest);
  $("browseUploadFilesBtn").addEventListener("click", () => $("uploadFilesInput").click());
  $("uploadFilesInput").addEventListener("change", (e) => addUploadFiles(e.target.files));

  const uploadDrop = $("uploadDropZone");
  uploadDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadDrop.classList.add("drag-over");
  });
  uploadDrop.addEventListener("dragleave", () => uploadDrop.classList.remove("drag-over"));
  uploadDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadDrop.classList.remove("drag-over");
    addUploadFiles(e.dataTransfer.files);
  });

  $("submitUploadIngestBtn").addEventListener("click", submitUploadIngest);
  $("submitUrlIngestBtn").addEventListener("click", submitBatchUrlIngest);

  let filterDebounce = null;
  $("catalogFilterInput").addEventListener("input", (e) => {
    clearTimeout(filterDebounce);
    filterDebounce = setTimeout(() => {
      state.catalogQuery = e.target.value;
      state.catalogOffset = 0;
      loadCatalogItems();
    }, 220);
  });
  $("catalogPrevBtn").addEventListener("click", () => {
    state.catalogOffset = Math.max(0, state.catalogOffset - state.catalogLimit);
    loadCatalogItems();
  });
  $("catalogNextBtn").addEventListener("click", () => {
    state.catalogOffset += state.catalogLimit;
    loadCatalogItems();
  });

  // Active Learning
  $("runAlSampleBtn").addEventListener("click", runUncertaintySampling);
  $("addAlPairBtn").addEventListener("click", () => {
    const id = $("alManualItemId").value.trim();
    const txt = $("alManualText").value.trim();
    if (!id) return toast("Enter an item_id.", "error");
    addPairToQueue(id, txt);
    $("alManualItemId").value = "";
    $("alManualText").value = "";
  });
  $("loadDemoPairsBtn").addEventListener("click", () => {
    const pairs = state.demoAssets.suggested_training_pairs || [];
    if (pairs.length === 0) return toast("No demo training pairs found.", "info");
    pairs.forEach((p) => addPairToQueue(p.item_id, p.text));
    toast(`Loaded ${pairs.length} suggested training pairs`, "success");
  });
  $("startFineTuneBtn").addEventListener("click", startFineTuning);
  $("jumpToCompareBtn").addEventListener("click", () => {
    switchTab("search");
    $("compareAdapterToggle").checked = true;
    toast("Adapter comparison enabled — run any query to see Before vs. After!", "info");
  });

  // Collections
  $("openCreateCollectionBtn").addEventListener("click", openCreateCollectionModal);
  $("runDemoSeedBtn").addEventListener("click", () => triggerDemoSeed(null));

  // System
  $("refreshSystemBtn").addEventListener("click", loadSystemDashboard);
  $("runSmokeGateBtn").addEventListener("click", () => runEval("smoke"));
  $("runRepBenchmarkBtn").addEventListener("click", () => runEval("benchmark"));
}

async function boot() {
  initTheme();
  wireEvents();
  renderFilterRows();
  renderAlPairsQueue();
  await Promise.all([refreshCoreState(), loadDemoAssets()]);
}

boot();
