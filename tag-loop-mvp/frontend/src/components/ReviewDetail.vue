<script setup>
import { computed, inject, onMounted, onUnmounted, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';
import RecordEvidence from './RecordEvidence.vue';
const props = defineProps({ review: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { record, draft, savingId, reanalyzingId, loading, cases, noteRequired } = props.review;
const asset = computed(() => record.value?.governance);
const locked = computed(() => savingId.value === record.value?.id);
const protection = ref({ operator: '', note: '' });
const protectionBusy = ref(false);
const reason = ref('');
watch(() => record.value?.id, () => {
  reason.value = ''; protection.value = { operator: localStorage.getItem('tagloop.reviewer') || '', note: '' };
});
async function saveProtection() {
  if (protectionBusy.value) return;
  const item = record.value;
  protectionBusy.value = true;
  try {
    await post(`/api/batches/${item.batch_id}/protection/${item.id}`, protection.value);
    await ws.loadBatches();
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
  if (!record.value || record.value.reviewed || savingId.value || event.target?.closest?.('input,textarea,select,button,a,[contenteditable]')) return;
  const labels = ws.state.data?.labels || [];
  const index = Number(event.key) - 1;
  if (index >= 0 && index < labels.length) props.review.chooseLabel(labels[index]);
  if (event.key === 'ArrowLeft') move(-1);
  if (event.key === 'ArrowRight') move(1);
  if (event.key === 'Enter') { event.preventDefault(); props.review.save(); }
}
onMounted(() => document.addEventListener('keydown', keydown));
onUnmounted(() => document.removeEventListener('keydown', keydown));
</script>
<template>
  <article id="reviewDetail" class="review-detail">
    <p v-if="loading" role="status">正在读取记录…</p>
    <template v-else-if="record && draft">
      <div class="record-head"><h2 tabindex="-1">{{ record.external_id || '#' + record.id }}</h2><span>{{ record.reviewed ? '人工已确认' : '等待确认' }}</span></div>
      <div class="button-row"><button @click="move(-1)">上一条</button><button @click="move(1)">下一条</button></div>
      <p class="record-text preserve">{{ record.text }}</p>
      <section v-if="asset" class="review-section"><h3>用途和归属</h3><dl class="asset-review-facts"><div v-for="(label, key) in {asset_path:'资产路径',category:'申报类别',purpose:'业务用途',owner:'责任部门',sharing:'共享范围',revision:'内容版本',scan_category:'授权扫描类别'}" :key="key"><dt>{{ label }}</dt><dd>{{ asset[key] || '未填写' }}</dd></div></dl><p v-if="asset.inherited_from_batch">已沿用上期审核结果。</p></section>
      <div class="machine-summary"><div><span>机器建议</span><strong>{{ record.machine_label || '待生成' }}</strong><small>{{ record.engine }} · {{ record.prompt_version }}</small></div><b>{{ Math.round((record.confidence || 0) * 100) }}%</b></div>
      <RecordEvidence :record="record" />
      <section class="review-section"><h3>本库历史审核参考</h3><article v-for="item in cases" :key="item.id || item.record_id"><strong>{{ item.human_label || item.label }} · {{ item.reviewer }}</strong><p>{{ item.text }}</p><p>{{ item.review_note }}</p><p v-if="item.same_asset">同一资产 · {{ item.comparison?.different?.map(field => field.field).join('、') || '条件一致' }}</p></article><p v-if="!cases.length">暂无相关人工审核案例。</p></section>
      <section v-if="!ws.state.data?.pilot_mode" class="review-section"><button @click="generateReason">生成审核理由建议</button><p>{{ reason }}</p></section>
      <section v-if="record.reviewed" class="final-review"><h3>最终级别 · {{ record.human_label }}</h3><p>审核人 {{ record.reviewer }} · {{ record.reviewed_at }}</p><p>{{ record.review_note }}</p></section>
      <form v-else @submit.prevent="review.save()">
        <fieldset :disabled="locked"><legend>人工确认数据级别</legend>
          <div class="review-label-grid"><button v-for="label in ws.state.data?.labels || []" :key="label" type="button" class="label-button" :class="{ 'is-selected': label === draft.label }" :data-select-label="label" @click="review.chooseLabel(label)">{{ label }}</button></div>
          <label v-if="asset">最终类别<input id="finalAssetCategory" v-model="draft.category" maxlength="500" required /></label>
          <label v-if="record.batch_id">审核人<input id="reviewerInput" v-model="draft.reviewer" maxlength="100" required /></label>
          <label>审核说明 <small>{{ noteRequired ? '修改级别或类别时必填' : '选填' }}</small><textarea id="reviewNote" v-model="draft.note" maxlength="1000" :required="noteRequired" placeholder="可补充核对依据" /></label>
          <div class="button-row"><button id="reanalyzeButton" type="button" :disabled="reanalyzingId === record.id" @click="review.reanalyze()">{{ reanalyzingId === record.id ? '正在重算…' : '重新给出建议' }}</button><button id="saveReviewButton" class="button primary" :disabled="!!savingId || review.bulkSaving.value">{{ locked ? '保存中…' : '确认并保存' }}</button></div>
        </fieldset>
      </form>
      <section v-if="asset?.protection_action" class="review-section"><h3>安全检查记录</h3><p>{{ asset.protection_action }}</p><p v-if="asset.protection_status === 'applied'">已记录 · {{ asset.protection_operator }} · {{ asset.protection_note }}</p><form v-else @submit.prevent="saveProtection"><label>谁做的<input v-model="protection.operator" required maxlength="100" /></label><label>做了什么（可填工单号）<input v-model="protection.note" required maxlength="1000" /></label><button :disabled="protectionBusy">保存检查记录</button></form></section>
    </template>
    <p v-else class="empty-state">从左侧选择一条记录，查看建议和依据。</p>
  </article>
</template>
