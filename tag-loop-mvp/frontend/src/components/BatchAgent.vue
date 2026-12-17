<script setup>
import { computed, inject, onUnmounted, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';

const props = defineProps({ review: { type: Object, required: true } });
const emit = defineEmits(['filter']);
const ws = inject(workspaceKey);
const { state, batch } = ws;
const plan = ref(null);
const busy = ref(false);
const error = ref('');
const reviewer = ref(localStorage.getItem('tagloop.reviewer') || '');
const waiting = computed(() => Math.max(0, batch.value.total - batch.value.suggested - batch.value.failed));
let version = 0;
let timer;
function current(id, kb) {
  return state.batchId === id && state.kb === kb && state.view === 'review';
}
async function refresh() {
  clearTimeout(timer);
  const sequence = ++version;
  const id = state.batchId, kb = state.kb;
  plan.value = null;
  error.value = '';
  if (!current(id, kb)) return;
  if (waiting.value > 0) {
    timer = setTimeout(async () => {
      try { await ws.loadBatches(); }
      catch { if (sequence === version) error.value = '读取进度失败，请重试。'; return; }
      if (sequence === version && current(id, kb)) refresh();
    }, 2000);
    return;
  }
  try {
    const result = await post(`/api/batches/${id}/agent-plan`, { knowledge_base: kb });
    if (version !== sequence || !current(id, kb)) return;
    plan.value = result;
    reviewer.value ||= localStorage.getItem('tagloop.reviewer') || '';
  } catch (e) { if (sequence === version) error.value = e.message; }
}
watch(() => [state.batchId, state.kb, batch.value?.reviewed, batch.value?.suggested, batch.value?.failed],
  refresh, { immediate: true });
onUnmounted(() => { ++version; clearTimeout(timer); });

async function finish() {
  const snapshot = plan.value;
  if (!snapshot || busy.value || snapshot.waiting || snapshot.individual || !reviewer.value.trim()) return;
  const { batch_id: id, knowledge_base: kb, token } = snapshot;
  if (!current(id, kb)) return;
  busy.value = true;
  try {
    await post(`/api/batches/${id}/agent-confirm`, { reviewer: reviewer.value.trim(), knowledge_base: kb, token });
    localStorage.setItem('tagloop.reviewer', reviewer.value.trim());
    if (current(id, kb)) {
      const download = document.createElement('a');
      download.href = `/api/batches/${id}/export.csv`;
      download.download = '';
      download.click();
      ws.notify('本期已确认，已请求下载最终结果。');
    }
    await ws.loadBatches(true);
  } catch (e) {
    if (current(id, kb)) {
      error.value = e.message;
      plan.value = null;
    }
  } finally { busy.value = false; }
}
</script>

<template>
  <section class="agent-box" aria-label="AI 分级助手">
    <h3>AI 分级助手</h3>
    <p v-if="error" class="error" role="alert">{{ error }} <button @click="refresh">重新检查</button></p>
    <p v-else-if="waiting" role="status">正在查本库制度和历史案例，还剩 {{ waiting }} 条。处理完后先看需要你判断的记录。</p>
    <p v-else-if="!plan" role="status">正在核对本期结果…</p>
    <template v-else>
      <p>逐条核对 <b>{{ plan.individual }}</b> 条　常规项 <b>{{ plan.regular }}</b> 条
        <span v-for="(count, grade) in plan.grades" :key="grade"> · {{ grade }} {{ count }} 条</span>
      </p>
      <div class="button-row">
        <button v-if="plan.individual" class="primary" @click="emit('filter', 'individual')">先核对这 {{ plan.individual }} 条</button>
        <button v-if="plan.regular" @click="emit('filter', 'bulk')">查看常规项明细</button>
      </div>
      <template v-if="!plan.individual && !plan.waiting">
        <p v-if="review.hasEdits.value">有尚未保存的修改。请先保存修改的记录，再确认整批。</p>
        <form v-else class="workflow-actions" @submit.prevent="finish">
          <label>审核人<input v-model.trim="reviewer" maxlength="100" required /></label>
          <button class="primary" :disabled="busy || review.bulkSaving.value || review.savingId.value || !reviewer">
            {{ busy ? '正在保存…' : '按建议确认剩余 ' + plan.regular + ' 条并导出' }}
          </button>
        </form>
      </template>
    </template>
  </section>
</template>
