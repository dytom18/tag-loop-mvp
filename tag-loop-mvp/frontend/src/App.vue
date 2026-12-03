<script setup>
import { computed, onMounted, provide, watch } from 'vue';
import { createWorkspace, workspaceKey } from './stores/workspace.js';
import { useTableImport } from './composables/useTableImport.js';
import { useReview } from './composables/useReview.js';
import ClassificationView from './views/ClassificationView.vue';
import TrainingView from './views/TrainingView.vue';
import KnowledgeView from './views/KnowledgeView.vue';
import RulesView from './views/RulesView.vue';
import ImportPreviewDialog from './components/ImportPreviewDialog.vue';
const ws = createWorkspace(); provide(workspaceKey, ws);
const { state } = ws;
const importer = useTableImport(() => state.kb, ws.openBatch, ws.notify);
const review = useReview(ws);
const tabs = { home: '分类分级', training: '模型训练' };
const dailyView = computed(() => ['home', 'review'].includes(state.view));
const waiting = computed(() => state.data?.stats?.waiting || 0);
watch(() => state.kb, () => { importer.cancel(); review.clearSelection(); ws.loadDocuments().catch(error => ws.notify(error.message, true)); });
async function loadWorkspace() {
  state.loading = true;
  try {
    await Promise.all([ws.refresh(), ws.loadBatches()]);
    const [hashView, query] = location.hash.slice(1).split('?');
    const legacy = new URLSearchParams(location.search);
    const view = hashView || legacy.get('view');
    if (['home', 'review', 'training', 'model', 'rules'].includes(view)) state.view = view;
    const requestedBatch = new URLSearchParams(query).get('batch') ?? legacy.get('batch') ?? '';
    state.batchId = requestedBatch === 'all' ? '' : requestedBatch;
    const batch = state.batches.find(item => item.batch_id === state.batchId);
    if (batch) {
      state.kb = batch.knowledge_base;
      if (state.view === 'home') state.view = 'review';
    }
    await ws.loadDocuments();
  } catch (error) { state.data = null; ws.notify(error.message, true); }
  finally { state.loading = false; }
}
onMounted(loadWorkspace);
</script>
<template>
  <a class="skip-link" href="#mainContent">跳到主要内容</a>
  <header class="app-header"><div class="header-inner"><a class="brand" href="#home" @click.prevent="ws.navigate('home', '')"><span class="brand-mark">▦</span><span><strong>分级台</strong><small>本地数据分级工作台</small></span></a><nav class="primary-nav" aria-label="主要工作区"><button v-for="(label, view) in tabs" :key="view" class="nav-item" :class="{ 'is-active': view === 'home' ? dailyView : state.view === view }" @click="ws.navigate(view)">{{ label }}<em v-if="view === 'home' && waiting">待核对 {{ waiting }}</em></button></nav><div class="management-nav"><button class="text-action" @click="ws.navigate('model')">企业制度</button><button class="text-action" @click="ws.navigate('rules')">规则设置</button><span class="connection-state">{{ state.data ? '本地服务已连接' : '正在连接服务' }}</span></div></div></header>
  <main id="mainContent"><p v-if="state.loading" role="status">正在加载工作区…</p><template v-else-if="state.data"><ClassificationView v-if="dailyView" :importer="importer" :review="review" /><TrainingView v-else-if="state.view === 'training'" /><KnowledgeView v-else-if="state.view === 'model'" /><RulesView v-else-if="state.view === 'rules'" /></template><section v-else class="panel"><h1>暂时无法连接后端</h1><p>请确认 Flask 接口服务已启动，然后重新连接。</p><button @click="loadWorkspace">重新连接</button></section></main>
  <ImportPreviewDialog :importer="importer" />
  <div class="toast-stack" aria-live="polite"><div v-for="item in state.messages" :key="item.id" class="toast" :class="{ error: item.error }">{{ item.message }}</div></div>
</template>
