<script setup>
import { computed, inject, nextTick, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post, waitForTask } from '../api/client.js';
import ReviewQueue from '../components/ReviewQueue.vue';
import ReviewDetail from '../components/ReviewDetail.vue';
import BatchAgent from '../components/BatchAgent.vue';
const props = defineProps({ review: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { state, batch } = ws;
const assisted = computed(() => batch.value?.agent_mode && !state.data?.pilot_mode);
const { filter, queue, selected, bulkReviewer, bulkSaving, skipped } = props.review;
const actions = ref();
const showFilters = ref(false);
const query = ref('');
const modes = computed(() => ({
  pending: '全部待审',
  ...(batch.value && !allReviewed.value ? { bulk: '常规项批量确认', individual: '逐条核对' } : {}),
  ...(!allReviewed.value ? { urgent: '优先核对' } : {}),
  reviewed: '已确认', all: '全部记录',
}));
const publisher = ref(localStorage.getItem('tagloop.reviewer') || '');
const busy = ref(false);
const allReviewed = computed(() => !!batch.value && batch.value.reviewed === batch.value.total);
const canDownloadFinal = computed(() => !!batch.value?.published_at || (allReviewed.value && !batch.value.inventory_round));
watch(() => [state.kb, state.batchId, state.view], () => {
  if (state.view !== 'review') { props.review.clearSelection(); return; }
  filter.page = 1;
  showFilters.value = false;
  filter.q = query.value = '';
  filter.status = batch.value ? (allReviewed.value ? 'reviewed' : 'pending') : (state.focusId ? 'pending' : 'all');
  if (assisted.value && !allReviewed.value && !state.focusId) filter.status = 'individual';
  const focusId = state.focusId;
  state.focusId = null;
  props.review.clearSelection();
  props.review.loadQueue(focusId ? { focusId } : { selectFirst: true });
}, { immediate: true });
watch(() => batch.value?.suggested, (_, previous) => {
  if (state.view === 'review' && previous != null && batch.value && !allReviewed.value) props.review.loadQueue();
});
watch(allReviewed, async done => {
  if (!done || state.view !== 'review') return;
  publisher.value ||= localStorage.getItem('tagloop.reviewer') || '';
  filter.q = query.value = '';
  filter.status = 'reviewed';
  changeFilter();
  await nextTick();
  actions.value?.focus();
});
async function publish() {
  const id = state.batchId;
  busy.value = true;
  try {
    await post(`/api/batches/${id}/publish`, { publisher: publisher.value });
    await ws.loadBatches(true);
    if (assisted.value && state.batchId === id && state.view === 'review') {
      await nextTick();
      actions.value?.querySelector('[data-testid="final-export"]')?.click();
    }
    ws.notify('本期结果已保存');
  }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function retry() {
  busy.value = true;
  try { const data = await post(`/api/batches/${state.batchId}/retry`); await waitForTask(data.task); await ws.loadBatches(true); await props.review.loadQueue(); }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
function setStatus(status) { filter.status = status; query.value = filter.q; changeFilter(); }
function changeFilter() { filter.page = 1; props.review.clearSelection(); props.review.loadQueue({ selectFirst: true }); }
const selectable = computed(() => queue.value.items.filter(item =>
  item.bulk_review_token && !props.review.hasDraft(item.id)));
function all(checked) { for (const item of selectable.value) props.review.toggle(item.id, checked); }
</script>
<template>
  <section>
    <section v-if="batch" ref="actions" tabindex="-1" class="enterprise-workflow">
      <div class="batch-info">
        <h2>{{ batch.knowledge_base }} · {{ batch.inventory_round || batch.batch_id.slice(0, 8) }} · {{ allReviewed ? '本期已全部确认' : '还有 ' + (batch.total - batch.reviewed) + ' 条待核对' }}</h2>
        <div class="meter"><progress :value="batch.reviewed" :max="batch.total" aria-label="本期进度" />
          已确认 {{ batch.reviewed }}/{{ batch.total }} · 已生成 {{ batch.suggested }}/{{ batch.total }} · 沿用 {{ batch.inherited || 0 }} 条
        </div>
        <p v-if="batch.published_at">本期结果已保存。已记录 {{ batch.protection_done }}/{{ batch.total }} 条安全检查，可在已确认记录里补充。</p>
        <p v-else-if="allReviewed && !canDownloadFinal">请核对保存人姓名，保存本期结果后就能导出。</p>
        <p v-else-if="batch.failed" class="error">{{ batch.failed }} 条没生成建议，可以重试或手工定级。</p>
      </div>
      <div class="button-row">
        <template v-if="canDownloadFinal">
          <button @click="ws.navigate('home', '')">上传下一期清单</button>
          <a data-testid="final-export" class="button primary" :href="`/api/batches/${state.batchId}/export.csv`" download>导出最终结果</a>
        </template>
        <form v-else-if="allReviewed" class="workflow-actions" @submit.prevent="publish">
          <label>保存人<input id="workflowPublisher" v-model="publisher" required maxlength="100" /></label>
          <button class="primary" :disabled="busy || !publisher.trim()">{{ assisted ? '确认本期并导出' : '保存本期结果' }}</button>
        </form>
        <template v-else>
          <button v-if="batch.failed || batch.suggested + batch.failed < batch.total" :disabled="busy" @click="retry">继续生成建议</button>
          <details class="progress-export"><summary>下载当前进度</summary>
            <a class="button" :href="`/api/batches/${state.batchId}/export.csv`" download>下载进度 CSV</a>
          </details>
        </template>
      </div>
    </section>
    <BatchAgent v-if="assisted && !allReviewed" :key="state.batchId" :review="review"
      @filter="query = filter.q = ''; setStatus($event)" />
    <div class="segments review-modes">
      <button v-for="(name, key) in modes" :key="key" :aria-pressed="filter.status === key" @click="setStatus(key)">{{ name }}</button>
      <button v-if="batch" class="filter-toggle" :aria-expanded="showFilters" @click="showFilters = !showFilters; query = filter.q">
        {{ showFilters ? '收起筛选' : '切换清单 / 搜索' }}
      </button>
    </div>
    <div v-if="!showFilters && batch && filter.q" class="notice">正在筛选「{{ filter.q }}」 <button class="text-action" @click="filter.q = query = ''; changeFilter()">清空搜索</button></div>
    <div v-show="showFilters || !batch" class="review-toolbar">
      <label>知识库<select id="reviewKbFilter" :value="state.kb" @change="ws.selectKb($event.target.value); ws.navigate('review', '')">
        <option v-for="kb in ws.knowledgeBases.value" :key="kb">{{ kb }}</option>
      </select></label>
      <label>清单<select id="reviewBatchFilter" :value="state.batchId" @change="ws.navigate('review', $event.target.value)">
        <option value="">本库全部记录</option>
        <option v-for="item in state.batches.filter(b => b.knowledge_base === state.kb)" :key="item.batch_id" :value="item.batch_id">{{ item.inventory_round || '未标盘点期' }} · {{ item.batch_id.slice(0,8) }} · {{ item.reviewed }}/{{ item.total }}</option>
      </select></label>
      <form @submit.prevent="filter.q = query.trim(); changeFilter()">
        <label>搜索记录<input id="reviewSearch" type="search" v-model="query" placeholder="输入编号或关键词" @search="if (!query && filter.q) { filter.q = ''; changeFilter(); }" /></label><button>搜索</button>
      </form>
      <button @click="review.loadQueue()">刷新列表</button>
    </div>
    <form v-if="batch && filter.status === 'bulk'" class="bulk-controls" @submit.prevent="review.saveBulk()">
      <label><input type="checkbox" :checked="selectable.length > 0 && selectable.every(item => selected.has(item.id))"
        :disabled="bulkSaving || !selectable.length" @change="all($event.target.checked)" />勾选本页常规项</label>
      <span>已选 {{ selected.size }} 条，将按机器建议保存</span>
      <label>审核人<input id="bulkReviewer" v-model="bulkReviewer" :disabled="bulkSaving" required /></label>
      <button class="button primary" :disabled="bulkSaving || !selected.size">{{ bulkSaving ? '保存中…' : '确认所选常规项' }}</button>
    </form>
    <p v-for="item in skipped" :key="item.id" class="error">{{ item.id }} · {{ item.reason }}</p>
    <p v-if="batch && filter.status === 'bulk' && !queue.items.length && batch.reviewed < batch.total" class="notice">
      当前没有能勾选的常规项。<button class="text-action" @click="filter.q = query = ''; setStatus('individual')">查看要逐条核对的记录</button>
    </p>
    <div class="review-shell"><ReviewQueue :review="review" /><ReviewDetail :review="review" /></div>
  </section>
</template>
