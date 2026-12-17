<script setup>
import { computed, onMounted, onUnmounted, provide, ref, watch } from 'vue';
import { request } from './api/client.js';
import { createWorkspace, workspaceKey } from './stores/workspace.js';
import { useTableImport } from './composables/useTableImport.js';
import { useReview } from './composables/useReview.js';
import Icon from './components/Icon.vue';
import ClassificationView from './views/ClassificationView.vue';
import TrainingView from './views/TrainingView.vue';
import KnowledgeView from './views/KnowledgeView.vue';
import RulesView from './views/RulesView.vue';
import EnterpriseExperimentView from './views/EnterpriseExperimentView.vue';
import ImportPreviewDialog from './components/ImportPreviewDialog.vue';
const ws = createWorkspace(); provide(workspaceKey, ws);
const { state } = ws;
const importer = useTableImport(() => state.kb, ws.openBatch, ws.notify);
const review = useReview(ws);
const tabs = { home: '分类分级', training: '模型训练', model: '企业制度', rules: '规则设置' };
const dailyView = computed(() => ['home', 'review'].includes(state.view));
const backendStartPath = '/_local/backend-start';
const backendOffline = ref(false);
const canStartBackend = ref(null);
const startingBackend = ref(false);
const startupError = ref('');
watch(() => state.kb, () => { importer.cancel(); review.clearSelection(); ws.loadDocuments().catch(error => ws.notify(error.message, true)); });

watch(() => [state.view, state.batchId], () => {
  document.scrollingElement?.scrollTo?.(0, 0);
}, { flush: 'post' });

async function showBackendRecovery() {
  if (backendOffline.value) return;
  backendOffline.value = true;
  canStartBackend.value = null;
  try {
    const capability = await request(backendStartPath);
    canStartBackend.value = capability.available === true;
  } catch {
    canStartBackend.value = false;
  }
}

async function loadWorkspace() {
  const initial = !state.data;
  if (initial) state.loading = true;
  try {
    await Promise.all([ws.refresh(), ws.loadBatches()]);
    if (initial) {
      const [hashView, query] = location.hash.slice(1).split('?');
      const legacy = new URLSearchParams(location.search);
      const view = hashView || legacy.get('view');
      if (['home', 'review', 'training', 'model', 'rules'].includes(view)) state.view = view;
      if (view === 'experiments') state.view = state.data?.pilot_mode ? 'training' : 'experiments';
      const requestedBatch = new URLSearchParams(query).get('batch') ?? legacy.get('batch') ?? '';
      state.batchId = requestedBatch === 'all' ? '' : requestedBatch;
      const batch = state.batches.find(item => item.batch_id === state.batchId);
      if (batch) {
        state.kb = batch.knowledge_base;
        if (state.view === 'home') state.view = 'review';
      }
    }
    await ws.loadDocuments();
    backendOffline.value = false;
    startupError.value = '';
  } catch (error) {
    if (initial) state.data = null;
    showBackendRecovery();
    ws.notify(error.message, true);
  }
  finally { state.loading = false; }
}

async function startBackend() {
  if (!canStartBackend.value || startingBackend.value) return;
  startingBackend.value = true;
  startupError.value = '';
  try {
    const deadline = Date.now() + 45000;
    let result = await request(backendStartPath, {
      method: 'POST', headers: { 'X-TagLoop-Local': 'start-backend' },
    });
    while (result.state === 'starting' && Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 500));
      result = await request(backendStartPath);
    }
    if (result.state !== 'ready') {
      throw new Error(result.message || '还没等到后端就绪。你可以重新连接，或查看 logs/mvp.err.log。');
    }
    await loadWorkspace();
  } catch (error) {
    startupError.value = error.message;
  } finally {
    startingBackend.value = false;
  }
}

onMounted(() => {
  window.addEventListener('tagloop:backend-unreachable', showBackendRecovery);
  loadWorkspace();
});
onUnmounted(() => window.removeEventListener('tagloop:backend-unreachable', showBackendRecovery));
</script>
<template>
  <a class="skip-link" href="#mainContent">跳到主要内容</a>
  <header class="app-header">
    <div class="header-inner">
      <a class="brand" href="#home" @click.prevent="ws.navigate('home', '')">
        <span class="brand-mark"><Icon name="layers" :size="25" /></span>分级台
      </a>
      <nav class="primary-nav" aria-label="主要工作区">
        <button v-for="(label, view) in tabs" :key="view" class="nav-item"
                :aria-current="(view === 'home' ? dailyView : state.view === view || (view === 'training' && state.view === 'experiments')) ? 'page' : undefined"
                @click="ws.navigate(view)"><Icon :name="view" />{{ label }}</button>
      </nav>
      <span class="connection-state" :class="{ online: !backendOffline && state.data }">
        {{ backendOffline ? '后端未连接' : state.data ? '本地服务已连接' : '正在连接服务' }}
      </span>
    </div>
  </header>
  <main id="mainContent">
    <section v-if="backendOffline" class="panel" aria-labelledby="backendRecoveryTitle">
      <component :is="state.data ? 'h2' : 'h1'" id="backendRecoveryTitle">暂时无法连接后端</component>
      <p v-if="startingBackend" role="status">正在启动后端，服务就绪后会自动连接…</p>
      <p v-else-if="canStartBackend">点「启动后端」，就绪后网页会自动连上。</p>
      <p v-else-if="canStartBackend === false">请先双击项目里的 start.bat 启动服务，再点「重新连接」。</p>
      <p v-if="startupError" role="alert">{{ startupError }}</p>
      <div class="button-row">
        <button v-if="canStartBackend" id="startLocalBackend" class="primary" :disabled="startingBackend || state.loading" @click="startBackend">启动后端</button>
        <button :disabled="startingBackend || state.loading" @click="loadWorkspace">重新连接</button>
      </div>
    </section>
    <p v-if="state.loading && !backendOffline" role="status">正在加载工作区…</p>
    <template v-else-if="state.data">
      <ClassificationView v-if="dailyView" :importer="importer" :review="review" />
      <TrainingView v-else-if="state.view === 'training'" />
      <EnterpriseExperimentView v-else-if="state.view === 'experiments' && !state.data.pilot_mode" />
      <KnowledgeView v-else-if="state.view === 'model'" />
      <RulesView v-else-if="state.view === 'rules'" />
    </template>
  </main>
  <ImportPreviewDialog :importer="importer" />
  <div class="toast-stack" aria-live="polite"><div v-for="item in state.messages" :key="item.id" class="toast" :class="{ error: item.error }">{{ item.message }}</div></div>
</template>
