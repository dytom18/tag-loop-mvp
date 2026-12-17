<script setup>
import { computed, inject, onMounted, onUnmounted, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';
import RecordEvidence from './RecordEvidence.vue';
import InvestigationPanel from './InvestigationPanel.vue';
const props = defineProps({ review: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { record, draft, savingId, reanalyzingId, loading, cases, noteRequired } = props.review;
const asset = computed(() => record.value?.governance);
const agent = computed(() => record.value?.fusion?.agent);
const locked = computed(() => savingId.value === record.value?.id || props.review.bulkSaving.value);
const protection = ref({ operator: '', note: '' });
const protectionBusy = ref(false);
const reason = ref('');
const gradeChanged = computed(() => noteRequired.value && record.value?.machine_label);
const policy = computed(() => (record.value?.fusion?.rag?.items || record.value?.rag?.items || []).find(item => item.kind === 'policy'));
const fields = { category: '类别', purpose: '用途', sharing: '共享范围', owner: '责任部门' };
const reasonText = {
  '最终判断置信度偏低': '模型把握较低',
  '最高两个级别的概率接近': '两个等级的分数接近',
  '高风险证据触发安全升高': '发现敏感内容，已调高建议等级',
};
const reasons = computed(() => (record.value?.fusion?.review_reasons || []).map(value => reasonText[value] || value));
const position = computed(() => props.review.queue.value.items.findIndex(item => item.id === record.value?.id));
watch(() => record.value?.id, () => {
  reason.value = ''; protection.value = { operator: localStorage.getItem('tagloop.reviewer') || '', note: '' };
});
async function saveProtection() {
  if (protectionBusy.value) return;
  const item = record.value;
  protectionBusy.value = true;
  try {
    await post(`/api/batches/${item.batch_id}/protection/${item.id}`, protection.value);
    await ws.loadBatches(true);
    if (record.value?.id === item.id) await props.review.select(item.id);
    ws.notify('安全检查已记录');
  } catch (error) { ws.notify(error.message, true); }
  finally { protectionBusy.value = false; }
}
async function generateReason() {
  const id = record.value.id;
  try { const data = await post(`/api/records/${id}/suggest-reason`, {}); if (record.value?.id === id) reason.value = `针对「${data.label}」的参考理由：${data.suggestion.reason}`; }
  catch (error) { ws.notify(error.message, true); }
}
function editRecord() {
  const focusId = record.value.id;
  props.review.filter.status = 'pending';
  props.review.filter.page = 1;
  props.review.clearSelection();
  props.review.loadQueue({ focusId });
}
async function move(offset) {
  const rows = props.review.queue.value.items;
  const index = rows.findIndex(item => item.id === record.value?.id);
  if (rows[index + offset]) { await props.review.select(rows[index + offset].id); return; }
  const page = props.review.filter.page + offset;
  if (page < 1 || page > props.review.queue.value.pages) return;
  props.review.filter.page = page;
  await props.review.loadQueue({ selectFirst: true });
  if (offset < 0) await props.review.select(props.review.queue.value.items.at(-1)?.id);
}
function keydown(event) {
  if (!record.value || record.value.reviewed || props.review.filter.status === 'bulk' || savingId.value || event.target?.closest?.('input,textarea,select,button,a,summary,[contenteditable]')) return;
  const labels = ws.state.data?.labels || [];
  const index = Number(event.key) - 1;
  if (index >= 0 && index < labels.length) props.review.chooseLabel(labels[index]);
  if (event.key === 'ArrowLeft') move(-1);
  if (event.key === 'ArrowRight') move(1);
  // Saving requires an explicit action on the form.
}
onMounted(() => document.addEventListener('keydown', keydown));
onUnmounted(() => document.removeEventListener('keydown', keydown));
</script>
<template>
  <article id="reviewDetail" class="review-detail">
    <p v-if="loading" role="status">正在读取记录…</p>
    <template v-else-if="record && draft">
      <div class="record-head">
        <h2 tabindex="-1">{{ record.external_id || '#' + record.id }}</h2>
        <div class="button-row">
          <button :disabled="position <= 0 && review.filter.page <= 1" @click="move(-1)">上一条</button>
          <button :disabled="position === review.queue.value.items.length - 1 && review.filter.page >= review.queue.value.pages" @click="move(1)">下一条</button>
        </div>
      </div>
      <p class="record-text preserve">{{ record.text }}</p>
      <dl v-if="asset" class="asset-review-facts">
        <div v-for="(label, key) in {category:'申报类别',purpose:'业务用途',owner:'责任部门',sharing:'共享范围'}" :key="key">
          <dt>{{ label }}</dt><dd>{{ asset[key] || '未填写' }}</dd>
        </div>
      </dl>
      <div class="machine-summary">
        <span>机器建议</span><strong>{{ record.machine_label || '暂无建议，请人工定级' }}</strong>
        <small v-if="record.engine === '企业制度规则'">按企业制度匹配</small>
        <small v-else-if="record.machine_label && record.confidence != null">模型分数 {{ Math.round(record.confidence * 100) }}%</small>
        <p v-if="record.analysis_error" class="error">{{ record.analysis_error }}</p>
        <p v-if="asset?.inherited_from_batch">已沿用上期审核结果。</p>
        <p v-if="reasons.length">{{ reasons.join('。') }}</p>
        <p v-if="policy">相关制度 · {{ policy.metadata?.title || '请展开下方查看原文' }} {{ policy.metadata?.version }}</p>
        <p v-else>未找到对应制度片段，请核对适用条款。</p>
      </div>
      <section v-if="agent && !asset?.inherited_from_batch" class="agent-box">
        <strong>{{ agent.verified ? '已核对制度条件' : '请先核实，暂勿直接采用机器建议' }}</strong>
        <p v-for="issue in agent.issues" :key="issue">{{ issue }}</p>
        <p v-if="agent.policy">相关原文 · {{ agent.policy.text }}</p>
        <p v-for="item in agent.cases" :key="item.id">本库案例 · {{ item.text }}（{{ item.label }}）{{ item.note }} {{ item.changes.join('，') }}</p>
        <details v-if="agent.steps"><summary>查看本次查证过程</summary>
          <small v-if="agent.workflow">调查方式 · {{ { direct: '规则明确，直接查历史', langgraph: 'LangGraph 安排查证步骤', python: '本地程序安排查证步骤' }[agent.workflow] }}</small>
          <p v-for="step in agent.steps" :key="step.tool">{{ step.by }} · {{ step.detail }}</p>
        </details>
      </section>
      <InvestigationPanel v-if="!ws.state.data?.pilot_mode" :key="'check-' + record.id" :record="record" />
      <details :key="record.id" class="evidence-details">
        <summary>查看制度原文、判断线索和历史案例（{{ cases.length }} 条）</summary>
        <p v-if="asset">资产路径 {{ asset.asset_path || '未填写' }} · 内容版本 {{ asset.revision || '未填写' }} · 扫描类别 {{ asset.scan_category || '未填写' }}</p>
        <p>{{ record.engine }} {{ record.prompt_version }}</p>
        <RecordEvidence :record="record" />
        <section class="review-section"><h3>本库历史审核参考</h3>
          <article v-for="item in cases" :key="item.id || item.record_id">
            <strong>{{ item.human_label || item.label }} · {{ item.reviewer }}</strong>
            <p>{{ item.text }}</p><p>{{ item.review_note }}</p>
            <strong v-if="item.same_asset">同一项数据的上次审核</strong>
            <p v-if="item.comparison?.same?.length">相同的地方 · {{ item.comparison.same.map(entry => fields[entry.field]).join('、') }}</p>
            <p v-for="entry in item.comparison?.different" :key="entry.field" class="change-notice">
              {{ fields[entry.field] }}变了，原来是「{{ entry.previous }}」，这次是「{{ entry.current }}」。
            </p>
            <p v-if="item.comparison?.missing?.length">缺信息，需核对 · {{ item.comparison.missing.map(entry => fields[entry.field]).join('、') }}</p>
          </article>
          <p v-if="!cases.length">暂无相关人工审核案例。</p>
        </section>
      </details>
      <section v-if="record.reviewed" class="final-review"><h3>最终级别 · {{ record.human_label }}</h3><p v-if="asset">最终类别 {{ asset.final_category || asset.category || '未填写' }}</p><p>审核人 {{ record.reviewer }} · {{ record.reviewed_at }}</p><p>{{ record.review_note }}</p></section>
      <p v-else-if="review.filter.status === 'bulk'" class="notice">
        {{ review.hasDraft(record.id) ? '这条有未保存的修改，已从批量确认中排除。' : '核对后勾选记录，在上方一起确认。' }}
        <button type="button" class="text-action" :disabled="review.bulkSaving.value" @click="editRecord">单独修改这条（清空勾选）</button>
      </p>
      <form v-else @submit.prevent="review.save()">
        <fieldset :disabled="locked"><legend>确认最终等级</legend>
          <div class="review-label-grid"><button v-for="label in ws.state.data?.labels || []" :key="label" type="button" class="label-button" :class="{ 'is-selected': label === draft.label }" :aria-pressed="label === draft.label" :data-select-label="label" @click="review.chooseLabel(label)">{{ label }}</button></div>
          <div class="form-grid"><label v-if="asset">最终类别<input id="finalAssetCategory" v-model="draft.category" maxlength="500" required /></label>
          <label v-if="record.batch_id">审核人<input id="reviewerInput" v-model="draft.reviewer" maxlength="100" required /></label></div>
          <p class="change-notice" v-if="gradeChanged">你把 {{ record.machine_label }} 改成了 {{ draft.label }}，请写下改级理由。</p>
          <label>审核说明（{{ noteRequired ? '修改级别时必填' : '选填' }}）<textarea id="reviewNote" v-model="draft.note" maxlength="1000" :required="noteRequired" rows="2" :placeholder="noteRequired ? '例如，邮箱用于身份核验，需要限制访问。' : '等级没变，可以留空。'" /></label>
          <p v-if="reason">{{ reason }}</p>
          <div class="button-row review-save">
            <button v-if="!ws.state.data?.pilot_mode" class="text-action" type="button" @click="generateReason">生成审核理由建议</button>
            <button id="reanalyzeButton" type="button" :disabled="reanalyzingId === record.id" @click="review.reanalyze()">{{ reanalyzingId === record.id ? '正在重算…' : '重新给出建议' }}</button><button id="saveReviewButton" class="button primary" :disabled="!!savingId || review.bulkSaving.value">{{ locked ? '保存中…' : '确认并保存' }}
            </button></div>
        </fieldset>
      </form>
      <section v-if="asset?.protection_action" class="review-section"><h3>安全检查记录</h3><p>{{ asset.protection_action }}</p><p v-if="asset.protection_status === 'applied'">已记录 · {{ asset.protection_operator }} · {{ asset.protection_note }}</p><form v-else @submit.prevent="saveProtection"><label>谁做的<input v-model="protection.operator" required maxlength="100" /></label><label>做了什么（可填工单号）<input v-model="protection.note" required maxlength="1000" /></label><button :disabled="protectionBusy">保存检查记录</button></form></section>
    </template>
    <p v-else class="empty-state">从左侧选择一条记录，查看建议和依据。</p>
  </article>
</template>
