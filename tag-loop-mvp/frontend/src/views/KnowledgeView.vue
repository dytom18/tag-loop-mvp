<script setup>
import { computed, inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { request, post } from '../api/client.js';
defineProps({ embedded: Boolean });
const ws = inject(workspaceKey);
const { state, knowledgeBases } = ws;
const form = ref({ title: '', version: 'v1', content: '' });
const docs = computed(() => state.documents[state.kb] || []);
const rules = computed(() => state.rules[state.kb]);
const busy = ref(false);
const drafts = ref(null);
const ruleVersion = ref('');
const draftVersion = ref('');
const tasks = ref([]);
let draftRequest = 0;
watch(() => state.kb, () => { ++draftRequest; drafts.value = null; ws.loadDocuments().catch(error => ws.notify(error.message, true)); }, { immediate: true });
async function saveDocument() {
  if (busy.value) return;
  const kb = state.kb; busy.value = true;
  try {
    await post('/api/knowledge/documents', { ...form.value, knowledge_base: kb });
    await Promise.all([ws.loadDocuments(kb, true), ws.refresh()]);
    ws.notify('制度已保存');
    if (state.kb === kb) { form.value = { title: '', version: 'v1', content: '' }; drafts.value = null; }
  } catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function removeDocument(id) {
  if (!window.confirm('确认删除这份制度？现有批次可能需要按新制度重新导入。')) return;
  const kb = state.kb;
  try { await request(`/api/knowledge/documents/${id}`, { method: 'DELETE' }); await Promise.all([ws.loadDocuments(kb, true), ws.refresh()]); if (state.kb === kb) drafts.value = null; }
  catch (error) { ws.notify(error.message, true); }
}
async function readPolicy(event) {
  const file = event.target.files[0]; if (file) form.value.content = await file.text(); event.target.value = '';
}
async function generateDrafts() {
  const kb = state.kb, version = ++draftRequest;
  try {
    const data = await request(`/api/governance/rule-drafts?knowledge_base=${encodeURIComponent(kb)}`);
    if (version !== draftRequest || kb !== state.kb) return;
    drafts.value = { ...data, knowledgeBase: kb, drafts: data.drafts.map(item => ({ ...item, selected: false })) };
  } catch (error) { if (version === draftRequest) ws.notify(error.message, true); }
}
async function enableDrafts() {
  if (busy.value || !drafts.value) return;
  const snapshot = drafts.value; busy.value = true;
  try {
    const selected = snapshot.drafts.filter(item => item.selected).map(({ id, category, sharing, protection }) => ({ id, category, sharing, protection }));
    await post('/api/governance/rule-drafts', { knowledge_base: snapshot.knowledgeBase, version: draftVersion.value, snapshot: snapshot.snapshot, selected });
    await ws.loadDocuments(snapshot.knowledgeBase, true);
    if (drafts.value === snapshot) drafts.value = null;
    ws.notify('所选规则已启用');
  } catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function uploadRules(event) {
  const file = event.target.files[0]; if (!file) return;
  const kb = state.kb;
  const body = new FormData(); body.append('file', file); body.append('knowledge_base', kb); body.append('version', ruleVersion.value);
  try { await request('/api/governance/rules', { method: 'POST', body }); await ws.loadDocuments(kb, true); ws.notify('规则表已启用'); }
  catch (error) { ws.notify(error.message, true); }
  event.target.value = '';
}
async function runTask(path, body = {}) {
  busy.value = true;
  try { await ws.task(path, { knowledge_base: state.kb, ...body }); ws.notify('后台任务已完成'); await refreshTasks(); }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function refreshTasks() {
  try { tasks.value = (await request('/api/tasks')).tasks || []; }
  catch (error) { ws.notify(error.message, true); }
}
</script>
<template>
  <section><header v-if="!embedded" class="section-heading"><h1>企业制度</h1><label>当前知识库<select :value="state.kb" @change="ws.selectKb($event.target.value)"><option v-for="kb in knowledgeBases" :key="kb">{{ kb }}</option></select></label></header>
    <section class="panel"><h2>企业制度</h2><form class="stack" @submit.prevent="saveDocument"><div class="form-grid"><label>制度标题<input id="documentFormTitle" v-model="form.title" required maxlength="500" /></label><label>制度版本<input id="documentFormVersion" v-model="form.version" required /></label><label>从 TXT 文件读取正文<input type="file" accept=".txt" @change="readPolicy" /></label></div><label>制度正文<textarea id="documentFormContent" v-model="form.content" required rows="7" maxlength="100000" /></label><button class="button primary" :disabled="busy">保存制度</button></form><article v-for="doc in docs" :key="doc.id || doc.document_id" class="review-section"><h3>{{ doc.title }} · {{ doc.version }}</h3><p class="preserve">{{ doc.content }}</p><button @click="removeDocument(doc.id || doc.document_id)">删除制度</button></article></section>
    <section class="panel"><h2>分级规则</h2><p>当前版本 {{ rules?.version || '尚未启用规则' }} · {{ rules?.rules?.length || 0 }} 条</p><button id="generateRuleDraftsButton" :disabled="busy" @click="generateDrafts">从制度生成规则草稿</button>
      <form v-if="drafts" class="stack" @submit.prevent="enableDrafts"><p v-if="!drafts.drafts.length">没有找到可以整理的规则，请核对制度内容。</p><fieldset v-for="item in drafts.drafts" :key="item.id" :disabled="busy || !!item.blocked_reason"><legend>{{ item.policy_title }} · {{ item.policy_version }}</legend><label><input v-model="item.selected" type="checkbox" />勾选此规则</label><p>{{ item.blocked_reason || (item.manual_only ? '这些条件需要人工核实，每期逐条审核。' : '可按类别和共享范围匹配，请核对原文。') }}</p><blockquote>{{ item.clause }}</blockquote><p>{{ item.condition }} · {{ item.label }}</p><div class="form-grid"><label>数据类别<input v-model="item.category" :readonly="!item.manual_only" :required="item.selected" /></label><label>共享范围<input v-model="item.sharing" :readonly="!item.manual_only" :required="item.selected" /></label><label>保护要求<textarea v-model="item.protection" :readonly="!item.manual_only" :required="item.selected" /></label></div></fieldset><label>新规则版本<input v-model="draftVersion" required /></label><button :disabled="busy || !drafts.drafts.some(item => item.selected)">启用所选规则</button></form>
      <details><summary>使用已有 CSV 规则表</summary><a href="/api/templates/asset-rules.csv" download>下载规则表模板</a><label>规则版本<input v-model="ruleVersion" /></label><label>启用规则表<input type="file" accept=".csv" :disabled="!ruleVersion || busy" @change="uploadRules" /></label></details><pre v-if="rules?.rules?.length">{{ JSON.stringify(rules.rules, null, 2) }}</pre>
    </section>
    <section v-if="!embedded" class="panel"><h2>服务与后台任务</h2><div class="service-grid"><article v-for="(engine, key) in state.data?.engines" :key="key"><strong>{{ engine.name || key }}</strong><p>{{ engine.running ? '运行中' : '未运行' }} · {{ engine.model || engine.encoder_id || '' }}</p></article></div><div class="button-row"><button @click="ws.refresh()">刷新服务状态</button><button @click="refreshTasks">刷新后台任务</button><button :disabled="busy" @click="runTask('/api/tasks/reindex')">重建检索索引</button><button :disabled="busy" @click="runTask('/api/tasks/sync-indexes')">同步检索索引</button></div><article v-for="task in tasks" :key="task.id"><strong>{{ task.kind || task.name || task.id }}</strong> · {{ task.status }}<p v-if="task.error" class="error">{{ task.error }}</p></article></section>
  </section>
</template>
