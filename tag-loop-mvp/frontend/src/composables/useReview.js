import { computed, reactive, ref } from 'vue';
import { request, post } from '../api/client.js';

export function useReview(workspace) {
  const filter = reactive({ status: 'pending', q: '', page: 1, page_size: 30 });
  const queue = ref({ items: [], total: 0, pages: 1 });
  const record = ref(null);
  const selectedId = ref(null);
  const loading = ref(false);
  const drafts = reactive({});
  const savingId = ref(null);
  const reanalyzingId = ref(null);
  const selected = ref(new Set());
  const bulkSaving = ref(false);
  const bulkReviewer = ref(localStorage.getItem('tagloop.reviewer') || '');
  const skipped = ref([]);
  const cases = ref([]);
  let selectionVersion = 0;
  let queueVersion = 0;
  let queueScope = '';
  const draft = computed(() => record.value ? drafts[record.value.id] : null);
  const scope = () => `${workspace.state.kb}:${workspace.state.batchId}`;
  const edited = d => !!d && !d.reviewed &&
    (d.labelEdited || !!d.note.trim() || d.category !== d.initialCategory);
  const hasEdits = computed(() => Object.values(drafts).some(d =>
    d.batch === workspace.state.batchId && edited(d)));
  const hasDraft = id => edited(drafts[id]);
  function ensureDraft(item) {
    const suggested = item.fusion?.agent?.verified === false ? '' : item.machine_label;
    if (!drafts[item.id]) drafts[item.id] = {
      batch: item.batch_id, reviewed: item.reviewed,
      initialCategory: item.governance?.final_category || item.governance?.category || item.governance?.scan_category || '',
      label: item.human_label || suggested || '', labelEdited: false,
      note: item.review_note || '', reviewer: item.reviewer || localStorage.getItem('tagloop.reviewer') || '',
      category: item.governance?.final_category || item.governance?.category || item.governance?.scan_category || '',
    };
    else if (!drafts[item.id].label && !drafts[item.id].labelEdited) drafts[item.id].label = item.human_label || suggested || '';
  }
  async function select(id) {
    const version = ++selectionVersion;
    const currentScope = scope();
    selectedId.value = id; record.value = null; cases.value = [];
    if (!id) { loading.value = false; return; }
    loading.value = true;
    try {
      const data = await request(`/api/records/${id}`);
      if (selectionVersion !== version || currentScope !== scope()) return;
      if (data.record.knowledge_base && data.record.knowledge_base !== workspace.state.kb) return;
      if (workspace.state.batchId && data.record.batch_id !== workspace.state.batchId) return;
      record.value = data.record; ensureDraft(data.record);
      request(`/api/records/${id}/similar?limit=3&with_reason=1`).then(result => {
        if (selectionVersion === version && currentScope === scope()) cases.value = result.cases || [];
      }).catch(() => {});
    } catch (error) { if (selectionVersion === version) workspace.notify(error.message, true); }
    finally { if (selectionVersion === version) loading.value = false; }
  }
  async function loadQueue({ selectFirst = false, focusId = null } = {}) {
    const version = ++queueVersion;
    const selection = selectionVersion;
    const currentScope = scope();
    const query = new URLSearchParams({ ...filter, batch_id: workspace.state.batchId, knowledge_base: workspace.state.kb });
    if (queueScope !== query.toString()) {
      selected.value = new Set(); queue.value = { items: [], total: 0, pages: 1 }; queueScope = query.toString();
    }
    const priorTokens = new Map(queue.value.items.map(item => [item.id, item.bulk_review_token]));
    try {
      const data = await request(`/api/records?${query}`);
      if (version !== queueVersion || currentScope !== scope()) return;
      selected.value = new Set(data.items.filter(item => selected.value.has(item.id) && !hasDraft(item.id) && item.bulk_review_token &&
        item.bulk_review_token === priorTokens.get(item.id)).map(item => item.id));
      if (Number.isInteger(data.page) && data.page > 0) {
        filter.page = data.page;
        query.set('page', data.page);
        queueScope = query.toString();
      }
      queue.value = data;
      if (selection !== selectionVersion) return;
      if (focusId) {
        await select(focusId);
      } else if (selectFirst || !selectedId.value || !data.items.some(item => item.id === selectedId.value)) {
        await select(data.items[0]?.id || null);
      }
      else if (!record.value?.machine_label && !drafts[selectedId.value]?.labelEdited && !drafts[selectedId.value]?.note.trim()) {
        await select(selectedId.value);
      }
    } catch (error) { if (version === queueVersion) workspace.notify(error.message, true); }
  }
  function clearSelection() {
    ++queueVersion; ++selectionVersion; selectedId.value = null;
    queue.value = { items: [], total: 0, pages: 1 };
    record.value = null; loading.value = false; selected.value = new Set(); cases.value = []; skipped.value = [];
  }
  function chooseLabel(label) {
    if (draft.value && savingId.value !== record.value?.id) { draft.value.label = label; draft.value.labelEdited = true; }
  }
  const noteRequired = computed(() => {
    const previousLabel = record.value?.human_label || record.value?.machine_label;
    return !!previousLabel && !!draft.value && draft.value.label !== previousLabel;
  });
  async function save() {
    const item = record.value;
    if (!item || item.reviewed || savingId.value || bulkSaving.value) return;
    const value = { ...draft.value };
    if (!value.label) { workspace.notify('请先选择数据级别', true); return; }
    if (item.batch_id && !value.reviewer.trim()) { workspace.notify('请填写审核人', true); return; }
    if (noteRequired.value && !value.note.trim()) { workspace.notify('改了级别，请填写理由', true); return; }
    const version = selectionVersion;
    const currentScope = scope();
    savingId.value = item.id;
    try {
      const data = await post(`/api/records/${item.id}/review`, {
        label: value.label, note: value.note.trim(), reviewer: value.reviewer.trim(), category: value.category.trim(),
      });
      if (value.reviewer) localStorage.setItem('tagloop.reviewer', value.reviewer);
      delete drafts[item.id];
      workspace.trackTask(data.result?.task);
      if (currentScope !== scope()) return;
      workspace.applyState(data.state);
      let refreshError = '';
      try { await workspace.loadBatches(true); }
      catch (error) { refreshError = error.message; }
      if (currentScope !== scope()) return;
      if (refreshError) workspace.notify(`审核已保存，批次刷新失败：${refreshError}`, true);
      else workspace.notify('审核结果已保存');
      if (version !== selectionVersion || currentScope !== scope() || workspace.state.view !== 'review') return;
      record.value = null; selectedId.value = null;
      await loadQueue({ selectFirst: true });
    } catch (error) { workspace.notify(error.message, true); }
    finally { savingId.value = null; }
  }
  async function reanalyze() {
    const item = record.value;
    if (!item || item.reviewed || reanalyzingId.value || savingId.value === item.id) return;
    const version = selectionVersion;
    const currentScope = scope();
    reanalyzingId.value = item.id;
    try {
      await post(`/api/records/${item.id}/reanalyze`, { engine: 'fusion' });
      const data = await request(`/api/records/${item.id}`);
      if (version !== selectionVersion || currentScope !== scope()) return;
      record.value = data.record; ensureDraft(data.record);
      if (!drafts[item.id].labelEdited) {
        drafts[item.id].label = data.record.fusion?.agent?.verified === false ? '' : data.record.machine_label;
      }
    } catch (error) { if (version === selectionVersion) workspace.notify(error.message, true); }
    finally { reanalyzingId.value = null; }
  }
  function toggle(id, checked) {
    const next = new Set(selected.value);
    if (checked && !hasDraft(id)) next.add(id);
    else next.delete(id);
    selected.value = next;
  }
  async function saveBulk() {
    if (!workspace.state.batchId || bulkSaving.value || savingId.value) return;
    const items = queue.value.items.filter(item => selected.value.has(item.id) && !hasDraft(item.id) && item.bulk_review_token)
      .map(item => ({ id: item.id, token: item.bulk_review_token }));
    if (!items.length || !bulkReviewer.value.trim()) { workspace.notify('请选择记录并填写审核人', true); return; }
    const currentScope = scope();
    const version = selectionVersion;
    bulkSaving.value = true;
    try {
      const data = await post(`/api/batches/${workspace.state.batchId}/bulk-review`, { items, reviewer: bulkReviewer.value.trim() });
      localStorage.setItem('tagloop.reviewer', bulkReviewer.value.trim());
      for (const item of data.accepted) delete drafts[item.id];
      workspace.trackTask(data.accepted.map(item => item.task));
      if (currentScope !== scope()) return;
      workspace.applyState(data.state);
      let refreshError = '';
      try { await workspace.loadBatches(true); }
      catch (error) { refreshError = error.message; }
      if (currentScope !== scope()) return;
      skipped.value = data.skipped;
      const summary = `已确认 ${data.accepted.length} 条，跳过 ${data.skipped.length} 条`;
      if (refreshError) workspace.notify(`${summary}，批次刷新失败：${refreshError}`, true);
      else workspace.notify(summary);
      if (workspace.state.view !== 'review') return;
      await loadQueue({ selectFirst: version === selectionVersion });
    } catch (error) { workspace.notify(error.message, true); }
    finally { bulkSaving.value = false; }
  }
  return { filter, queue, record, selectedId, loading, drafts, draft, savingId, reanalyzingId, selected,
    bulkSaving, bulkReviewer, skipped, cases, noteRequired, select, loadQueue, clearSelection,
    chooseLabel, save, reanalyze, toggle, saveBulk, hasEdits, hasDraft };
}
