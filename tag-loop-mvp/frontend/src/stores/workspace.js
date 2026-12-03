import { computed, reactive } from 'vue';
import { request, post, waitForTask } from '../api/client.js';

export function createWorkspace() {
  const state = reactive({
    data: null, view: 'home', kb: localStorage.getItem('tagloop.currentKb') || '默认知识库',
    batchId: '', batches: [], messages: [], loading: false, documents: {}, rules: {},
  });
  let stateRequest;
  let batchOpenVersion = 0;
  let batchRequest;
  const documentRequests = new Map();
  const knowledgeBases = computed(() => [...new Set([
    state.kb, '默认知识库', ...Object.keys(state.data?.engines?.rag?.knowledge_bases || {}),
    ...(state.data?.knowledge_bases instanceof Array ? state.data.knowledge_bases.map(item => item.name || item.knowledge_base) : []),
    ...state.batches.map(item => item.knowledge_base), ...Object.keys(state.documents),
  ])].filter(Boolean));
  const batch = computed(() => state.batches.find(item => item.batch_id === state.batchId));
  function notify(message, error = false) {
    const item = { id: Date.now() + Math.random(), message, error };
    state.messages = [...state.messages.filter(entry => entry.message !== message), item].slice(-2);
    setTimeout(() => { state.messages = state.messages.filter(entry => entry !== item && entry.id !== item.id); }, 6000);
  }
  async function refresh() {
    if (!stateRequest) stateRequest = request('/api/state').then(data => { state.data = data; return data; })
      .finally(() => { stateRequest = null; });
    return stateRequest;
  }
  async function loadBatches() {
    if (!batchRequest) batchRequest = request('/api/batches').then(data => {
      state.batches = data.batches || []; return state.batches;
    }).finally(() => { batchRequest = null; });
    return batchRequest;
  }
  async function loadDocuments(kb = state.kb, force = false) {
    if (documentRequests.has(kb)) return documentRequests.get(kb);
    if (!force && state.documents[kb]) return state.documents[kb];
    const pending = Promise.all([
      request(`/api/knowledge/documents?knowledge_base=${encodeURIComponent(kb)}`),
      request(`/api/governance/rules?knowledge_base=${encodeURIComponent(kb)}`),
    ]).then(([docs, rules]) => {
      state.documents[kb] = docs.documents || []; state.rules[kb] = rules;
      return state.documents[kb];
    }).finally(() => documentRequests.delete(kb));
    documentRequests.set(kb, pending);
    return pending;
  }
  function selectKb(kb) {
    ++batchOpenVersion;
    const name = kb.trim() || '默认知识库';
    if (name !== state.kb) state.batchId = '';
    state.kb = name; localStorage.setItem('tagloop.currentKb', state.kb);
    return loadDocuments(state.kb);
  }
  function navigate(view, batchId = state.batchId) {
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
    await loadBatches();
    if (version === batchOpenVersion && knowledgeBase === state.kb) await openExistingBatch(payload.batch_id);
    else notify(`清单已导入「${knowledgeBase}」，可以稍后从该库继续核对`);
    if (payload.task) {
      notify(`已提交 ${payload.total} 条，正在生成建议`);
      try { await waitForTask(payload.task); await Promise.all([loadBatches(), refresh()]); }
      catch (error) { notify(error.message, true); }
    }
  }
  async function task(path, body) {
    const data = await post(path, body);
    const result = await waitForTask(data.task || data.result?.task);
    await refresh(); return result;
  }
  function trackTask(initial) {
    if (!initial) return;
    return waitForTask(initial).then(() => Promise.all([refresh(), loadBatches()]))
      .catch(error => notify(error.message, true));
  }
  return { state, knowledgeBases, batch, notify, refresh, loadBatches, loadDocuments, selectKb, navigate, openBatch, openExistingBatch, task, trackTask };
}

export const workspaceKey = Symbol('workspace');
