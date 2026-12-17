<script setup>
import { inject, ref, watch } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import { post } from '../api/client.js';
const ws = inject(workspaceKey);
const form = ref({ name: '', instructions: '', criteria: {}, notes: '' });
const busy = ref(false);
function resetForm() {
  const prompt = ws.state.data?.active_prompt;
  if (prompt) form.value = { name: prompt.name, instructions: prompt.instructions, criteria: { ...prompt.criteria }, notes: '' };
}
watch(() => ws.state.data?.active_prompt?.version, resetForm, { immediate: true });
async function save() {
  busy.value = true;
  try { await post('/api/prompts', { ...form.value, activate: true }); await ws.refresh(true); ws.notify('判断规则已启用'); }
  catch (error) { ws.notify(error.message, true); }
  finally { busy.value = false; }
}
async function activate(id) {
  try { await post(`/api/prompts/${id}/activate`); await ws.refresh(true); }
  catch (error) { ws.notify(error.message, true); }
}
</script>
<template><section class="panel"><h1>规则设置</h1><p>当前版本 {{ ws.state.data?.active_prompt?.version }}</p><form class="stack" @submit.prevent="save"><label>规则名称<input v-model="form.name" required /></label><label>判断原则<textarea v-model="form.instructions" required minlength="20" rows="5" /></label><label v-for="label in ws.state.data?.labels || []" :key="label">{{ label }}<textarea v-model="form.criteria[label]" required /></label><label>变更说明<textarea v-model="form.notes" /></label><div class="button-row"><button type="button" @click="resetForm">恢复当前版本</button><button class="button primary" :disabled="busy">保存并启用</button></div></form><h2>历史版本</h2><article v-for="prompt in ws.state.data?.prompts || []" :key="prompt.id" class="review-section"><strong>{{ prompt.name }} · {{ prompt.version }}</strong><p>{{ prompt.notes }}</p><button :disabled="!!prompt.is_active" @click="activate(prompt.id)">{{ prompt.is_active ? '当前启用' : '启用此版本' }}</button></article></section></template>
