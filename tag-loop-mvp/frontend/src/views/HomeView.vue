<script setup>
import { computed, inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';
import RecordEvidence from '../components/RecordEvidence.vue';
import Icon from '../components/Icon.vue';
import UploadArt from '../components/UploadArt.vue';
import KnowledgeView from './KnowledgeView.vue';
const agent = ref(false);
const props = defineProps({ importer: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { state, knowledgeBases } = ws;
const fileInput = ref(), creating = ref(false), preparing = ref(false), newKb = ref('');
const title = ref(''), text = ref(''), result = ref(null), busy = ref(false);
const dragging = ref(false), pendingOnly = ref(false), limit = ref(4);
const docs = computed(() => state.documents[state.kb]);
const rules = computed(() => state.rules[state.kb]);
const batches = computed(() => state.batches.filter(b => b.knowledge_base === state.kb));
const finished = item => !!item.published_at || (!item.inventory_round && item.total === item.reviewed);
const pending = computed(() => batches.value.filter(b => !finished(b)));
const visible = computed(() => pendingOnly.value ? pending.value : batches.value);
watch(pendingOnly, () => { limit.value = 4; });
watch(() => state.kb, () => {
  result.value = null; preparing.value = creating.value = pendingOnly.value = dragging.value = false;
  text.value = title.value = newKb.value = ''; limit.value = 4;
});
watch([title, text], () => { result.value = null; });
async function createKb() {
  const name = newKb.value.trim();
  if (!name) return;
  if (knowledgeBases.value.includes(name)) { ws.notify('这个名称已经有了，请直接从列表里选。', true); return; }
  try { await ws.selectKb(name); if (state.kb === name) preparing.value = true; }
  catch (error) { ws.notify(error.message, true); }
}
function upload(file) {
  return agent.value && !state.data?.pilot_mode ? props.importer.open(file, true) : props.importer.open(file);
}
function drop(event) {
  dragging.value = false;
  const files = event.dataTransfer.files;
  if (files.length !== 1) { ws.notify('一次只能上传一份表格。', true); return; }
  upload(files[0]);
}
async function analyze() {
  if (busy.value || !text.value.trim()) return;
  const kb = state.kb, input = text.value; busy.value = true;
  try {
    const data = await post('/api/documents/analyze', { title: title.value, text: text.value, engine: 'fusion', knowledge_base: kb });
    if (state.kb === kb && text.value === input) result.value = data.result;
    await ws.refresh(true);
  } catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
</script>
<template>
  <div class="home-grid" :class="{ expanded: preparing }">
    <section class="panel upload-panel" aria-label="上传清单">
      <div class="panel-title"><h2><Icon name="upload" />上传新清单</h2>
        <a href="/api/templates/asset-inventory.csv" download><Icon name="download" :size="16" />下载清单模板</a>
      </div>
      <div class="kb-row">
        <label for="workflowKnowledgeBase">按哪个知识库的制度分级？</label>
        <select id="workflowKnowledgeBase" :value="state.kb" @change="ws.selectKb($event.target.value)">
          <option v-for="kb in knowledgeBases" :key="kb">{{ kb }}</option>
        </select>
        <button :aria-expanded="creating" @click="creating = !creating; preparing = false">
          <Icon v-if="!creating" name="plus" :size="16" />{{ creating ? '取消新建' : '新建知识库' }}
        </button>
      </div>
      <form v-if="creating" class="workflow-actions" @submit.prevent="createKb">
        <label>新知识库名称<input v-model="newKb" required maxlength="100" placeholder="例如，澄禾零售 CRM" /></label>
        <button class="primary" :disabled="!newKb.trim()">继续添加制度</button>
      </form>
      <template v-else>
        <div v-if="docs?.length" class="policy-summary">
          <span><Icon name="check" :size="16" />{{ docs.length }} 份制度 · {{ rules?.version ? '规则 ' + rules.version : '未启用规则表' }}</span>
          <button class="text-action" @click="preparing = !preparing">{{ preparing ? '收起制度设置' : '查看或调整制度' }}</button>
        </div>
        <section v-if="preparing" class="inline-policy" aria-label="本次企业制度设置">
          <KnowledgeView embedded />
          <button v-if="docs?.length" class="primary" @click="preparing = false">制度已准备，继续上传 <Icon name="arrow" /></button>
          <button v-else @click="preparing = false">返回选库</button>
        </section>
        <template v-else-if="docs?.length">
          <label v-if="!state.data?.pilot_mode" class="agent-switch">
            <input type="checkbox" v-model="agent" />
            <span><strong>AI 分级助手</strong> · 缺资料、制度条件没写清时先问你。同类问题一起答，有风险的逐条核对，常规项最后一起确认。</span>
          </label>
          <button type="button" class="dropzone" :class="{ dragging }" aria-label="上传 Excel / CSV"
                  @click="fileInput.click()" @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="drop">
            <UploadArt />
            <strong>{{ dragging ? '松开鼠标，预览表格' : '拖入 Excel 或 CSV 表格' }}</strong>
            <span>支持 .xlsx 和 .csv。数据库导出的表名、字段名和注释也能直接导入。</span>
            <span class="button primary"><Icon name="upload" />上传 Excel / CSV</span>
          </button>
          <input ref="fileInput" type="file" accept=".xlsx,.csv" hidden @change="upload($event.target.files[0]); $event.target.value = ''" />
        </template>
        <div v-else-if="docs" class="first-policy">
          <UploadArt /><h3>先给这个库加一份制度</h3>
          <p>粘贴分级要求或选择 TXT 文件，保存后就能上传清单。</p>
          <button class="primary" @click="preparing = true"><Icon name="plus" />添加企业制度</button>
        </div>
        <p v-else role="status">正在读取企业制度…</p>
      </template>
      <details class="single-trial">
        <summary><Icon name="edit" />只想先试一条？<Icon name="chevron" /></summary>
        <p>填一段数据描述，生成建议后会加入当前库的待核对列表。</p>
        <form class="stack" @submit.prevent="analyze">
          <label>数据名称<input id="documentTitle" v-model="title" maxlength="500" :disabled="busy" /></label>
          <label>需要分级的内容<textarea id="documentText" v-model="text" required maxlength="100000" rows="3" :disabled="busy" placeholder="例如，客户邮箱，用于售后回访，只有客服部能看。" /></label>
          <button id="analyzeButton" class="primary" :disabled="busy || !text.trim()">{{ busy ? '正在分析…' : '生成本次分级建议' }}</button>
        </form>
        <article v-if="result" class="review-section"><h2>{{ result.prediction.label }}</h2>
          <button @click="ws.navigate('review', '', result.record.record_id)">继续核对这条数据</button>
          <RecordEvidence :record="result.prediction" />
        </article>
      </details>
    </section>
    <section class="panel recent-work">
      <div class="panel-title"><h2><Icon name="history" />继续已有的清单</h2>
        <button class="text-action" @click="ws.navigate('review', '')">本库全部记录 <Icon name="chevron" :size="15" /></button>
      </div>
      <template v-if="batches.length">
        <div class="segments" aria-label="清单筛选">
          <button :aria-pressed="!pendingOnly" @click="pendingOnly = false">全部 {{ batches.length }}</button>
          <button :aria-pressed="pendingOnly" @click="pendingOnly = true">待处理 {{ pending.length }}</button>
        </div>
        <ul>
          <li v-for="item in visible.slice(0, limit)" :key="item.batch_id">
            <div>
              <strong>{{ item.inventory_round || '未标盘点期' }}</strong>
              <small>{{ item.created_at?.slice(0,10) }} · 编号 {{ item.batch_id.slice(0,8) }}</small>
              <div class="meter"><progress :value="item.reviewed" :max="item.total" aria-label="核对进度" />已确认 {{ item.reviewed }}/{{ item.total }}</div>
            </div>
            <button :class="{ 'text-action': finished(item) }" @click="ws.openExistingBatch(item.batch_id)">
              {{ finished(item) ? '查看结果' : item.reviewed === item.total ? '去保存' : '继续核对' }}<Icon name="chevron" :size="15" />
            </button>
          </li>
        </ul>
        <button v-if="visible.length > limit" class="text-action show-more" @click="limit += 6">显示更多清单</button>
        <p v-if="!visible.length" class="empty-state">本库清单都处理完了。</p>
      </template>
      <div v-else class="empty-work">
        <Icon name="file" :size="38" /><h3>这个库还没有清单</h3>
        <p>上传后，核对进度会保存在这里。<br />下次回来，直接接着上次的进度做。</p>
      </div>
    </section>
  </div>
</template>
