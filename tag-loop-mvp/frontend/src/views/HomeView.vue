<script setup>
import { computed, inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';
import RecordEvidence from '../components/RecordEvidence.vue';
import KnowledgeView from './KnowledgeView.vue';
defineProps({ importer: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { state, knowledgeBases } = ws;
const fileInput = ref(), creating = ref(false), preparing = ref(false), newKb = ref('');
const title = ref(''), text = ref(''), result = ref(null), busy = ref(false);
const docs = computed(() => state.documents[state.kb]);
const batches = computed(() => state.batches.filter(b => b.knowledge_base === state.kb));
watch(() => state.kb, () => { result.value = null; preparing.value = false; });
async function createKb() {
  if (!newKb.value.trim()) return;
  try { await ws.selectKb(newKb.value); creating.value = false; preparing.value = true; }
  catch (error) { ws.notify(error.message, true); }
}
async function analyze() {
  if (busy.value) return;
  const kb = state.kb; busy.value = true;
  try {
    const data = await post('/api/documents/analyze', { title: title.value, text: text.value, engine: 'fusion', knowledge_base: kb });
    if (state.kb === kb) result.value = data.result;
    await ws.refresh();
  } catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
</script>
<template>
  <section class="panel upload-panel" aria-label="上传清单">
    <h2>上传这次要处理的表格</h2><p>支持 Excel 和 CSV。先预览、核对列对应，确认后才会导入。</p>
    <div class="workflow-actions"><label>本次使用的企业制度库<select id="workflowKnowledgeBase" :value="state.kb" @change="ws.selectKb($event.target.value)"><option v-for="kb in knowledgeBases" :key="kb">{{ kb }}</option></select></label><button @click="creating = !creating">新建知识库</button></div>
    <form v-if="creating" class="workflow-actions" @submit.prevent="createKb"><label>新知识库名称<input v-model="newKb" required maxlength="100" /></label><button class="primary">继续添加制度</button></form>
    <div class="policy-summary">
      <template v-if="docs?.length"><span class="ready-dot"></span><span>已准备 {{ docs.length }} 份制度 · {{ state.rules[state.kb]?.version || '尚未启用规则表，可在核对时查看制度' }}</span><button class="text-action" @click="preparing = !preparing">{{ preparing ? '收起制度设置' : '查看或调整制度' }}</button></template>
      <template v-else><p>{{ docs ? '这个库还没有企业制度。先添加一次，以后可以直接选用。' : '正在读取企业制度…' }}</p><button v-if="docs" class="primary" @click="preparing = true">添加企业制度</button></template>
    </div>
    <section v-if="preparing" class="inline-policy" aria-label="本次企业制度设置"><KnowledgeView embedded /><button v-if="docs?.length" class="primary" @click="preparing = false">制度已准备，继续上传</button></section>
    <div class="upload-action" v-if="docs?.length && !preparing"><button class="button primary upload-button" @click="fileInput.click()">上传 Excel / CSV</button><a href="/api/templates/asset-inventory.csv" download>下载清单模板</a></div>
    <input ref="fileInput" type="file" accept=".xlsx,.csv" hidden @change="importer.open($event.target.files[0]); $event.target.value = ''" />
  </section>
  <section v-if="batches.length" class="panel recent-work"><h2>继续已有的清单</h2><p>审核进度已经保存，不用重复上传。</p><ul><li v-for="item in batches.slice(0, 6)" :key="item.batch_id"><div><strong>{{ item.inventory_round || item.batch_id.slice(0, 8) }}</strong><small>{{ item.total }} 条 · 已确认 {{ item.reviewed }} 条{{ item.published_at ? ' · 已保存本期结果' : '' }}</small></div><button @click="ws.openExistingBatch(item.batch_id)">{{ item.published_at ? '查看结果与下载' : '继续核对' }}</button></li></ul></section>
  <details class="panel single-trial"><summary>只想先试一条？</summary><p>输入一条描述，先看看建议。整批数据请使用上面的上传入口。</p><form class="stack" @submit.prevent="analyze"><label>数据名称<input id="documentTitle" v-model="title" maxlength="500" /></label><label>需要分级的内容<textarea id="documentText" v-model="text" required maxlength="100000" rows="4" /></label><button id="analyzeButton" class="button primary" :disabled="busy">{{ busy ? '正在分析…' : '生成本次分级建议' }}</button></form><article v-if="result" class="review-section"><h2>{{ result.prediction.label }}</h2><RecordEvidence :record="result.prediction" /><button @click="ws.navigate('review', '')">继续核对这条数据</button></article></details>
</template>

