async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  let payload = null;
  if (contentType.includes("application/json")) {
    payload = await response.json();
  } else {
    const text = await response.text();
    payload = { detail: text };
  }
  if (!response.ok) {
    const message =
      (payload && (payload.detail || payload.message)) ||
      `Request failed (${response.status})`;
    const err = new Error(message);
    err.status = response.status;
    err.payload = payload;
    throw err;
  }
  return payload;
}

export const api = {
  getHealth: () => requestJson("/health"),
  listModels: () => requestJson("/models"),
  listCollections: () => requestJson("/collections"),
  getCollection: (id) => requestJson(`/collections/${encodeURIComponent(id)}`),
  createCollection: (body) =>
    requestJson("/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  updateCollection: (id, body) =>
    requestJson(`/collections/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteCollection: (id) =>
    requestJson(`/collections/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  listItems: (collectionId, { limit = 48, offset = 0, q = "" } = {}) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (q && q.trim()) params.set("q", q.trim());
    return requestJson(`/collections/${encodeURIComponent(collectionId)}/items?${params.toString()}`);
  },

  itemImageUrl: (collectionId, itemId) =>
    `/collections/${encodeURIComponent(collectionId)}/items/${encodeURIComponent(itemId)}/image`,

  ingestItemsJson: (collectionId, items) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/items`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    }),

  ingestFromLinks: (collectionId, { links, group_id, metadata, item_id_prefix }) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/items/from-links`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        links,
        group_id: group_id || undefined,
        metadata: metadata || undefined,
        item_id_prefix: item_id_prefix || "web",
      }),
    }),

  uploadItemsForm: (collectionId, formData) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/items/upload`, {
      method: "POST",
      body: formData,
    }),

  searchText: (collectionId, { query_text, top_k, group_by, filter, use_adapter }) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query_text,
        top_k,
        group_by,
        filter: filter || undefined,
        use_adapter,
      }),
    }),

  searchImage: (collectionId, { fileBlob, filename = "query.png", top_k, group_by, filter, use_adapter }) => {
    const fd = new FormData();
    fd.append("file", fileBlob, filename);
    fd.append("top_k", String(top_k));
    fd.append("group_by", String(Boolean(group_by)));
    fd.append("use_adapter", String(Boolean(use_adapter)));
    if (filter && Object.keys(filter).length > 0) {
      fd.append("filter", JSON.stringify(filter));
    }
    return requestJson(`/collections/${encodeURIComponent(collectionId)}/search`, {
      method: "POST",
      body: fd,
    });
  },

  searchImageUrl: (collectionId, { image_url, top_k, group_by, filter, use_adapter }) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_url,
        top_k,
        group_by,
        filter: filter || undefined,
        use_adapter,
      }),
    }),

  sampleUncertainty: (collectionId, { sample_size, k_clusters }) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/active-learning/sample`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_size, k_clusters }),
    }),

  startFineTune: (collectionId, { training_pairs, epochs, learning_rate }) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/active-learning/fine-tune`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ training_pairs, epochs, learning_rate }),
    }),

  getActiveLearningStatus: (collectionId) =>
    requestJson(`/collections/${encodeURIComponent(collectionId)}/active-learning/status`),

  getDemoAssets: () => requestJson("/demo/assets"),
  seedDemo: (body) =>
    requestJson("/demo/seed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  getObservabilitySummary: (limit = 40) =>
    requestJson(`/observability/summary?limit=${limit}`),

  getEvaluationStatus: () => requestJson("/evaluation/status"),
  runEvaluation: (body) =>
    requestJson("/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};
