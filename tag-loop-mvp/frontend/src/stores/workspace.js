import { computed, reactive } from 'vue';
import { request, post, waitForTask } from '../api/client.js';

export function createWorkspace() {
  const state = reactive({
    data: null, view: 'home', kb: localStorage.getItem('tagloop.currentKb') || '默认知识库',
    batchId: '', focusId: null, batches: [], messages: [], loading: false,
    documents: Object.create(null), rules: Object.create(null),
  });
  let batchOpenVersion = 0;
  const requests = new Map();
  const knowledgeBases = computed(() => [...new Set([
    state.kb, '默认知识库', ...Object.keys(state.data?.engines?.rag?.knowledge_bases || {}),
    ...(state.data?.knowledge_bases instanceof Array ? state.data.knowledge_bases.map(item => item.name || item.knowledge_base) : []),
    ...state.batches.map(item => item.knowledge_base), ...Object.keys(state.documents),
  ])].filter(Boolean));
  const batch = computed(() => state.batches.find(item => item.batch_id === state.batchId));
  function notify(message, error = false) {
    const item = { id: Date.now() + Math.random(), message, error };
    state.messages = [...state.messages.filter(entry => entry.message !== message), item].slice(-2);
    setTimeout(() => { state.messages = state.messages.filter(entry => entry !== item && entry.id !== item.id); }, error ? 6000 : 2600);
  }
  // Share ordinary reads. A write must start a fresh read, and the old one
  // must neither commit its response nor clear the newer request.
  function readLatest(key, force, read, commit, current) {
    if (!force && requests.has(key)) return requests.get(key);
    const pending = read().then(data => {
      if (requests.get(key) !== pending) return requests.get(key) ?? current();
      commit(data);
      return current();
    }).finally(() => {
      if (requests.get(key) === pending) requests.delete(key);
    });
    requests.set(key, pending);
    return pending;
  }
  function applyState(data) {
    requests.delete('state');
    state.data = data;
  }
  function refresh(force = false) {
    return readLatest('state', force, () => request('/api/state'),
      data => { state.data = data; }, () => state.data);
  }
  function loadBatches(force = false) {
    return readLatest('batches', force, () => request('/api/batches'),
      data => { state.batches = data.batches || []; }, () => state.batches);
  }
  async function loadDocuments(kb = state.kb, force = false) {
    const key = 'documents:' + kb;
    if (!force && !requests.has(key) && state.documents[kb]) return state.documents[kb];
    return readLatest(key, force, () => Promise.all([
      request(`/api/knowledge/documents?knowledge_base=${encodeURIComponent(kb)}`),
      request(`/api/governance/rules?knowledge_base=${encodeURIComponent(kb)}`),
    ]), ([docs, rules]) => {
      state.documents[kb] = docs.documents || []; state.rules[kb] = rules;
    }, () => state.documents[kb]);
  }
  function selectKb(kb) {
    ++batchOpenVersion;
    const name = kb.trim() || '默认知识库';
    if (name !== state.kb) state.batchId = '';
    state.kb = name; localStorage.setItem('tagloop.currentKb', state.kb);
    return loadDocuments(state.kb);
  }
  function navigate(view, batchId = state.batchId, focusId = null) {
    state.focusId = focusId;
    ++batchOpenVersion;
    if (view === 'home' && batchId) view = 'review';
    state.view = view; state.batchId = batchId;
    history.replaceState(null, '', `#${view}${batchId ? '?batch=' + encodeURIComponent(batchId) : ''}`);
  }
  async function openExistingBatch(id) {
    const item = state.batches.find(entry => entry.batch_id === id);
    if (!item) { notify('找不到这个批次，请刷新后重试', true); return; }
    const loading = selectKb(item.knowledge_base);
    const version = batchOpenVersion;
    await loading;
    if (version !== batchOpenVersion || state.kb !== item.knowledge_base) return;
    navigate('review', id);
  }
  async function openBatch(payload) {
    const knowledgeBase = state.kb;
    const version = batchOpenVersion;
    localStorage.setItem('tagloop.lastPolicyBatch', payload.batch_id);
    await loadBatches(true);
    if (version === batchOpenVersion && knowledgeBase === state.kb) await openExistingBatch(payload.batch_id);
    else notify(`清单已导入「${knowledgeBase}」，可以稍后从该库继续核对`);
    if (payload.task) {
      notify(`已提交 ${payload.total} 条，正在生成建议`);
      try { await waitForTask(payload.task); await Promise.all([loadBatches(true), refresh(true)]); }
      catch (error) { notify(error.message, true); }
    }
  }
  async function task(path, body) {
    const data = await post(path, body);
    const result = await waitForTask(data.task || data.result?.task);
    await refresh(true); return result;
  }
  async function trackTask(initial) {
    const tasks = (Array.isArray(initial) ? initial : [initial]).filter(Boolean);
    if (!tasks.length) return;
    const results = await Promise.allSettled(tasks.map(item => waitForTask(item)));
    const failed = results.filter(result => result.status === 'rejected');
    if (failed.length) notify(`${failed.length} 个后台任务未完成，${failed[0].reason.message}`, true);
    try { await Promise.all([refresh(true), loadBatches(true)]); }
    catch (error) { notify(error.message, true); }
  }
  return { state, knowledgeBases, batch, notify, refresh, applyState, loadBatches, loadDocuments, selectKb, navigate, openBatch, openExistingBatch, task, trackTask };
}

export const workspaceKey = Symbol('workspace');
