<script setup>
import { inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post, waitForTask } from '../api/client.js';
import ReviewQueue from '../components/ReviewQueue.vue';
import ReviewDetail from '../components/ReviewDetail.vue';
const props = defineProps({ review: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { state, batch } = ws;
const { filter, queue, selected, bulkReviewer, bulkSaving, skipped } = props.review;
const publisher = ref(localStorage.getItem('tagloop.reviewer') || '');
const busy = ref(false);
watch(() => [state.kb, state.batchId, state.view], () => {
  if (state.view !== 'review') { props.review.clearSelection(); return; }
  filter.page = 1;
  filter.status = batch.value && batch.value.reviewed === batch.value.total ? 'reviewed' : 'pending';
  props.review.clearSelection(); props.review.loadQueue({ selectFirst: true });
}, { immediate: true });
watch(() => batch.value?.suggested, () => { if (state.view === 'review') props.review.loadQueue(); });
watch(() => batch.value?.reviewed, value => {
  if (state.view === 'review' && batch.value && value === batch.value.total && filter.status === 'pending') {
    filter.status = 'reviewed'; props.review.loadQueue({ selectFirst: true });
  }
});
async function publish() {
  busy.value = true;
  try { await post(`/api/batches/${state.batchId}/publish`, { publisher: publisher.value }); await ws.loadBatches(); ws.notify('本期结果已保存'); }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function retry() {
  busy.value = true;
  try { const data = await post(`/api/batches/${state.batchId}/retry`); await waitForTask(data.task); await ws.loadBatches(); await props.review.loadQueue(); }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
function changeFilter() { filter.page = 1; props.review.clearSelection(); props.review.loadQueue({ selectFirst: true }); }
function all(checked) { for (const item of queue.value.items) if (item.bulk_review_token) props.review.toggle(item.id, checked); }
</script>
<template>
  <section>
    <div v-if="batch" class="enterprise-workflow"><h2>{{ batch.reviewed === batch.total ? '本期已全部确认' : '核对并确认分级' }}</h2><p>{{ batch.knowledge_base }} · {{ batch.inventory_round }} · 已生成 {{ batch.suggested }}/{{ batch.total }} · 已确认 {{ batch.reviewed }}/{{ batch.total }} · 沿用 {{ batch.inherited || 0 }} 条</p><progress :value="batch.reviewed" :max="batch.total" />
      <div class="button-row"><a v-if="batch.published_at" data-testid="final-export" class="button primary" :href="`/api/batches/${state.batchId}/export.csv`" download>导出最终结果</a><details v-else class="progress-export"><summary>下载当前进度</summary><p>包含尚未确认的记录，不是最终结果。</p><a class="button outline" :href="`/api/batches/${state.batchId}/export.csv`" download>下载进度 CSV</a></details><button v-if="batch.failed || batch.suggested + batch.failed < batch.total" :disabled="busy" @click="retry">继续生成建议</button><button v-if="batch.published_at" @click="ws.navigate('home', '')">上传下一期清单</button><button @click="filter.status = 'reviewed'; changeFilter()">查看已确认记录</button></div>
      <form v-if="batch.inventory_round && batch.reviewed === batch.total && !batch.published_at" class="workflow-actions" @submit.prevent="publish"><label>保存人<input id="workflowPublisher" v-model="publisher" required maxlength="100" /></label><button class="button primary" :disabled="busy">保存本期结果</button></form>
      <p v-if="batch.published_at">本期结果已保存，可以导出。安全检查记录 {{ batch.protection_done }}/{{ batch.total }}，可在已确认记录中继续补充。</p><p v-else-if="batch.reviewed === batch.total">全部核对完成。填写保存人，保存本期结果后即可导出最终结果。</p><p v-else>还有 {{ batch.total - batch.reviewed }} 条待核对；全部确认后，这里会显示保存和最终导出入口。</p>
    </div>
    <header class="section-heading"><h2>分类建议与人工核对</h2><p>先核对类别和级别，必要时展开制度与历史案例。常规项可勾选批量确认，每条都会留痕。</p></header>
    <div class="review-toolbar"><label>知识库<select id="reviewKbFilter" :value="state.kb" @change="ws.selectKb($event.target.value); state.batchId = ''"><option v-for="kb in ws.knowledgeBases.value" :key="kb">{{ kb }}</option></select></label><label>批次<select id="reviewBatchFilter" v-model="state.batchId" @change="ws.navigate('review', state.batchId)"><option value="">本库全部记录</option><option v-for="item in state.batches.filter(b => b.knowledge_base === state.kb)" :key="item.batch_id" :value="item.batch_id">{{ item.inventory_round || item.batch_id.slice(0,8) }} · {{ item.reviewed }}/{{ item.total }}</option></select></label><label>审核状态<select id="reviewStatusFilter" v-model="filter.status" @change="changeFilter"><option value="pending">待审核</option><option v-if="batch" value="bulk">常规项批量确认</option><option v-if="batch" value="individual">需要逐条核对</option><option value="urgent">高优先级</option><option value="reviewed">已确认</option><option value="all">全部记录</option></select></label><form @submit.prevent="changeFilter"><label>搜索<input id="reviewSearch" v-model="filter.q" /></label><button>搜索</button></form><button @click="review.loadQueue()">刷新队列</button></div>
    <form v-if="batch && filter.status === 'bulk'" class="bulk-controls" @submit.prevent="review.saveBulk()"><label><input type="checkbox" :checked="queue.items.some(item => item.bulk_review_token) && queue.items.filter(item => item.bulk_review_token).every(item => selected.has(item.id))" :disabled="bulkSaving || !queue.items.length" @change="all($event.target.checked)" />勾选本页常规项</label><span>已选 {{ selected.size }} 条</span><label>审核人<input id="bulkReviewer" v-model="bulkReviewer" required /></label><button class="button primary" :disabled="bulkSaving || !selected.size">{{ bulkSaving ? '保存中…' : '确认所选常规项' }}</button></form>
    <p v-for="item in skipped" :key="item.id" class="error">{{ item.id }} · {{ item.reason }}</p>
    <div class="review-shell"><ReviewQueue :review="review" /><ReviewDetail :review="review" /></div>
  </section>
</template>
