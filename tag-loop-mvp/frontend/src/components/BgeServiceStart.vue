<script setup>
import { onMounted, onUnmounted, ref } from 'vue';
import { request } from '../api/client.js';

defineProps({ connected: Boolean });
const emit = defineEmits(['ready', 'offline']);
const endpoint = '/_local/bge-start';
const capability = ref(null);
const busy = ref(false);
const error = ref('');
const controller = new AbortController();
const { signal } = controller;

onMounted(async () => {
  try {
    capability.value = await request(endpoint, { signal });
    if (capability.value.available && capability.value.state !== 'ready') emit('offline');
  } catch {
    if (!signal.aborted) capability.value = { available: false };
  }
});
onUnmounted(() => controller.abort());

async function start() {
  if (busy.value) return;
  busy.value = true;
  error.value = '';
  try {
    const deadline = Date.now() + 120000;
    let result = await request(endpoint, {
      method: 'POST', headers: { 'X-TagLoop-Local': 'start-bge' }, signal,
    });
    while (result.state === 'starting' && Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 1000));
      signal.throwIfAborted();
      result = await request(endpoint, { signal });
    }
    if (result.state !== 'ready') {
      throw new Error(result.message || 'BGE 还没就绪。可以稍后重试，或查看 logs/bge.err.log。');
    }
    capability.value = { available: true, state: 'ready' };
    await request('/api/engine/connect-bge', { method: 'POST', signal });
    emit('ready');
  } catch (failure) {
    if (!signal.aborted) error.value = failure.message;
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <p v-if="busy" role="status">正在准备 BGE，服务就绪后会自动连接…</p>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <button v-if="capability?.available && (!connected || capability.state !== 'ready')" id="startBgeService" class="primary" type="button" :disabled="busy" @click="start">
    {{ capability.state === 'ready' ? '连接 BGE 服务' : '启动 BGE 服务' }}
  </button>
</template>
