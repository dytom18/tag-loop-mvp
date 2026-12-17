<script setup>
import { computed, inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { request } from '../api/client.js';
import BgeServiceStart from '../components/BgeServiceStart.vue';

const ws = inject(workspaceKey);
const { state, knowledgeBases } = ws;
const trainingKnowledgeBases = computed(() => [...new Set([
  state.kb, ...knowledgeBases.value, ...(state.data?.engines?.neural?.domains || []).map(item => item.domain),
])].filter(Boolean));
const busy = ref(false);
const importing = ref(false);
const loading = ref(false);
const exports = ref(null);
const reasonStatus = ref(null);
const tasks = ref([]);
const statusError = ref('');
const bgeOffline = ref(false);
const modelVersion = ref('1.0.0');
const ruleVersion = ref('');
let statusRequest = 0;
const validVersions = computed(() => /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(modelVersion.value.trim()) && !!ruleVersion.value.trim());
const serviceReady = computed(() => !bgeOffline.value && (!!state.data?.engines?.bge?.running || !!state.data?.engines?.neural?.available));
const reasonCanTrain = computed(() => reasonStatus.value?.model?.available &&
  reasonStatus.value.training_samples >= (reasonStatus.value.model.min_samples || 3));
const classification = computed(() => exports.value?.classification);
const reason = computed(() => exports.value?.reason);
const locked = computed(() => busy.value || importing.value);

watch(() => state.kb, () => {
  ++statusRequest; exports.value = null; reasonStatus.value = null; statusError.value = '';
  ruleVersion.value = state.rules[state.kb]?.version || '';
  refreshStatus();
}, { immediate: true });
watch(() => state.rules[state.kb]?.version, (value, previous) => {
  if (!ruleVersion.value || ruleVersion.value === previous) ruleVersion.value = value || '';
});

async function refreshStatus() {
  const kb = state.kb, version = ++statusRequest;
  loading.value = true; statusError.value = '';
  const query = '?knowledge_base=' + encodeURIComponent(kb);
  const results = await Promise.allSettled([
    request('/api/models/export/status' + query), request('/api/reason-model/status' + query), request('/api/tasks'),
  ]);
  if (version !== statusRequest || kb !== state.kb) return;
  exports.value = results[0].status === 'fulfilled' ? results[0].value : null;
  reasonStatus.value = results[1].status === 'fulfilled' ? results[1].value : null;
  tasks.value = results[2].status === 'fulfilled' ? results[2].value.tasks || [] : [];
  const failed = results.find(item => item.status === 'rejected');
  if (failed) statusError.value = failed.reason.message || '暂时读不到模型状态，请稍后刷新。';
  loading.value = false;
}
async function refreshAfterBge() {
  try {
    await ws.refresh(true);
    bgeOffline.value = false;
    await refreshStatus();
  } catch (error) {
    ws.notify(error.message, true);
  }
}
async function train(kind) {
  if (locked.value || state.data?.pilot_mode) return;
  const kb = state.kb;
  busy.value = true;
  try {
    await ws.task(kind === 'classification' ? '/api/tasks/train-adapter' : '/api/tasks/train-reason-model', { knowledge_base: kb });
    ws.notify(`「${kb}」${kind === 'classification' ? '分级' : '理由'}模型训练完成`);
    await refreshStatus();
  } catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function importSamples(event) {
  const file = event.target.files[0];
  if (!file || locked.value || state.data?.pilot_mode) return;
  const kb = state.kb; importing.value = true;
  const form = new FormData(); form.append('file', file); form.append('knowledge_base', kb);
  try {
    const data = await request('/api/import', { method: 'POST', body: form });
    ws.trackTask(data.task); await ws.refresh(true);
    ws.notify(`「${kb}」样本已导入，尚未启动模型训练`);
    await refreshStatus();
  } catch (error) { ws.notify(error.message, true); }
  finally { importing.value = false; event.target.value = ''; }
}
function downloadUrl(kind) {
  return '/api/models/export?' + new URLSearchParams({ knowledge_base: state.kb, kind,
    model_version: modelVersion.value.trim(), rule_version: ruleVersion.value.trim() });
}
function canExport(model) { return !locked.value && validVersions.value && model?.ready && model?.portable; }
</script>

<template>
  <section>
    <header class="section-heading"><div><h1>模型训练</h1><p>日常分级不需要先训练。这里用已确认的样本更新模型，也可以导出已有模型给其他项目调用。</p></div><label>训练哪个知识库<select id="trainingKnowledgeBase" :value="state.kb" :disabled="locked" @change="ws.selectKb($event.target.value)"><option v-for="kb in trainingKnowledgeBases" :key="kb">{{ kb }}</option></select></label></header>
    <p v-if="state.data?.pilot_mode" class="notice">当前是试点模式，不提供模型训练和训练样本导入。日常分级、审核和导出结果仍在分级流程中完成。</p>
    <p v-if="statusError" class="error" role="alert">{{ statusError }}</p>
    <div class="button-row">
      <button :disabled="loading || locked" @click="refreshStatus">{{ loading ? '正在读取模型状态…' : '刷新模型状态' }}</button>
      <a v-if="!state.data?.pilot_mode" class="button outline" href="#experiments" @click.prevent="ws.navigate('experiments')">企业分类实验</a>
    </div>

    <section v-if="!state.data?.pilot_mode" class="panel">
      <h2>准备训练样本</h2><p>本库已经确认的描述和级别可用于分级训练；填写过的审核理由可用于理由训练。请先核对答案，再开始训练。</p>
      <details><summary>导入以前已经审核过的样本</summary><p>上传带 text、label 列的 CSV。有标签的行存为训练样本，空标签的行进入待核对；导入不会自动训练模型。</p><label>历史审核样本 CSV<input id="trainingSampleFile" type="file" accept=".csv" :disabled="locked" @change="importSamples" /></label></details>
    </section>

    <div class="training-grid">
    <section class="panel">
      <h2>分级模型</h2><p>用你确认过的等级来练习判断。比如，下次遇到客户邮箱，应该建议 L2 还是 L3？</p>
      <p v-if="classification?.ready">已有模型 · 训练样本 {{ classification.sample_count || 0 }} 条 · {{ classification.base_model }}</p>
      <p v-else>{{ classification?.message || '还没有可导出的本库分级模型。' }}</p>
      <p v-if="classification?.classes?.length">支持级别：{{ classification.classes.join('、') }}</p>
      <p v-if="!serviceReady && !state.data?.pilot_mode" class="notice">还没连上 BGE 服务，连上后才可以开始训练。</p>
      <p v-if="serviceReady && state.data?.engines?.bge?.running">BGE 服务已连接</p>
      <div v-if="!state.data?.pilot_mode" class="button-row">
        <BgeServiceStart :connected="serviceReady" @offline="bgeOffline = true" @ready="refreshAfterBge" />
        <button id="trainClassificationModel" class="button primary" :disabled="locked || !serviceReady" @click="train('classification')">{{ busy ? '训练任务处理中…' : '训练本库 BGE 模型' }}</button>
      </div>
    </section>

    <section class="panel">
      <h2>理由模型（实验功能）</h2><p>学习你写过的审核说明。等级定好以后，它能帮你起草理由，最后由你核对。</p>
      <p>可用审核理由 {{ reasonStatus?.training_samples ?? '—' }} 条；至少需要 {{ reasonStatus?.model?.min_samples || 3 }} 条不同的有效理由。</p>
      <p>{{ reason?.ready ? `已有理由模型 · 训练样本 ${reason.sample_count || reasonStatus?.model?.sample_count || 0} 条` : reason?.message || '还没有可导出的理由模型。' }}</p>
      <p v-if="reasonStatus?.model?.error" class="error">{{ reasonStatus.model.error }}</p>
      <button v-if="!state.data?.pilot_mode" id="trainReasonModel" :disabled="locked || !reasonCanTrain" @click="train('reason')">训练理由模型</button>
    </section>

    </div>
    <section class="panel">
      <h2>下载模型，给其他项目使用</h2><p>导出只读取已有模型，不会启动训练。完整调用包包含模型、推理代码、依赖说明和调用示例；接收方安装说明中的运行环境后使用。</p>
      <div class="form-grid"><label>模型版本<input id="trainingModelVersion" v-model="modelVersion" :disabled="locked" placeholder="例如 1.0.0" /></label><label>对应的制度版本<input id="trainingRuleVersion" v-model="ruleVersion" :disabled="locked" placeholder="例如 CRM-v1" /></label></div>
      <p v-if="!validVersions" class="notice">请填写模型版本（例如 1.0.0）和对应的制度版本，再下载调用包。</p>
      <div class="button-row"><a v-if="canExport(classification)" id="exportClassificationModel" class="button outline" :href="downloadUrl('classification')" target="_blank" rel="noopener">下载分级模型调用包</a><button v-else disabled>分级模型暂不可导出</button><a v-if="canExport(reason)" id="exportReasonModel" class="button outline" :href="downloadUrl('reason')" target="_blank" rel="noopener">下载理由模型调用包</a><button v-else disabled>理由模型暂不可导出</button></div>
      <p v-if="classification?.ready && !classification?.portable" class="notice">{{ classification.message }}</p><p v-if="reason?.ready && !reason?.portable" class="notice">{{ reason.message }}</p>
      <p>调用包只提供模型判断或理由生成；其他项目仍需自行接入企业制度、人工审核和权限管理。</p>
    </section>
    <details class="panel"><summary>查看后台任务</summary><p v-if="!tasks.length">暂无后台任务。</p><article v-for="task in tasks" :key="task.id"><strong>{{ task.label || task.kind || task.id }}</strong> · {{ task.status }}<p v-if="task.error" class="error">{{ task.error }}</p></article></details>
  </section>
</template>
