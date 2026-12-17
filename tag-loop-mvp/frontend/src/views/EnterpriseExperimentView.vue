<script setup>
import { computed, inject, onMounted, onUnmounted, ref, watch } from 'vue';
import { request } from '../api/client.js';
import { workspaceKey } from '../stores/workspace.js';
import BgeServiceStart from '../components/BgeServiceStart.vue';
import InvestigationPanel from '../components/InvestigationPanel.vue';

const ws = inject(workspaceKey);
const endpoint = '/api/experiments/enterprise-heads';
const grades = { L1: 'L1 公开', L2: 'L2 内部', L3: 'L3 敏感', L4: 'L4 核心' };
const status = ref(null);
const checking = ref(false);
const running = ref(false);
const error = ref('');
const profile = ref('general');
const text = ref('');
const result = ref(null);
const controller = new AbortController();
const profileLabel = computed(() => status.value?.profiles?.find(item => item.id === result.value?.profile)?.label);
const formatScore = score => new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 1 }).format(score);

watch([profile, text], () => { result.value = null; error.value = ''; });

async function refreshStatus() {
  checking.value = true;
  try {
    status.value = await request(endpoint, { signal: controller.signal });
  } catch (failure) {
    if (!controller.signal.aborted) status.value = { available: false, message: failure.message };
  } finally {
    checking.value = false;
  }
}

async function refreshAfterBge() {
  await refreshStatus();
  await ws.refresh(true).catch(failure => ws.notify(failure.message, true));
}

async function predict() {
  if (running.value || !status.value?.available || !text.value.trim()) return;
  running.value = true;
  result.value = null;
  error.value = '';
  try {
    const response = await request(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile: profile.value, text: text.value.trim() }),
      signal: controller.signal,
    });
    result.value = response.result;
  } catch (failure) {
    if (!controller.signal.aborted) error.value = failure.message;
  } finally {
    running.value = false;
  }
}

const examples = {
  general: '公司官网对外公开的办公地址和客服电话，供访客联系。',
  crm: '客户联系邮箱。用于账号身份核验，仅限客服部内部使用。',
  hr: '面试评语中附有候选人的私人手机号，仅供招聘组联系。',
  fin: '下季度各部门的费用预算，用于内部审批，仅财务部可见。',
};

onMounted(refreshStatus);
onUnmounted(() => controller.abort());
</script>

<template>
  <section>
    <header class="section-heading">
      <div>
        <h1>企业分类实验</h1>
        <p>可以查本库的分级依据，也可以单独试一个行业模型。</p>
      </div>
      <a class="button outline" href="#training" @click.prevent="ws.navigate('training')">返回模型训练</a>
    </header>

    <InvestigationPanel />
    <section class="panel">
      <h2>单独试算行业模型</h2>
      <p v-if="checking" role="status">正在读取实验模型状态…</p>
      <template v-else-if="!status?.available">
        <p role="status">{{ status?.message }}</p>
        <div class="button-row">
          <BgeServiceStart :connected="!!ws.state.data?.engines?.bge?.running" @ready="refreshAfterBge" />
          <button type="button" @click="refreshStatus">重新检查模型</button>
        </div>
      </template>
      <form v-else @submit.prevent="predict">
        <label>用哪个模型试算？
          <select v-model="profile" :disabled="running">
            <option v-for="item in status.profiles" :key="item.id" :value="item.id">{{ item.label }}</option>
          </select>
        </label>
        <label>这份数据里有什么？谁会用？
          <textarea v-model="text" maxlength="4000" :disabled="running"
                    placeholder="例如客户联系邮箱，用于账号身份核验，仅限客服部内部使用。" />
        </label>
        <div class="button-row">
          <button class="button primary" :disabled="running || !text.trim()">{{ running ? '正在试算…' : '试算类别和等级' }}</button>
          <button type="button" class="button outline" :disabled="running" @click="text = examples[profile]">填入{{ status.profiles.find(item => item.id === profile)?.label }}示例</button>
        </div>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </form>
    </section>

    <section v-if="result" class="panel" aria-live="polite">
      <h2>试算结果</h2>
      <p>{{ profileLabel }} · {{ result.model_version }} · 待人工核对</p>
      <p v-if="result.business_category.low_confidence || result.sensitivity.low_confidence" class="notice">
        {{ result.business_category.low_confidence && result.sensitivity.low_confidence ? '类别和等级' : result.business_category.low_confidence ? '业务类别' : '敏感等级' }}把握较低，建议核对数据用途和谁能看到，再对照制度判断。
      </p>
      <table aria-label="分类和分级试算结果">
        <thead><tr><th>判断项</th><th>建议结果</th><th>模型分数</th></tr></thead>
        <tbody>
          <tr><th scope="row">业务类别</th><td>{{ result.business_category.label }}</td>
            <td>{{ formatScore(result.business_category.score) }}<span v-if="result.business_category.low_confidence"> · 把握较低</span></td></tr>
          <tr><th scope="row">敏感等级</th><td>{{ grades[result.sensitivity.label] || result.sensitivity.label }}</td>
            <td>{{ formatScore(result.sensitivity.score) }}<span v-if="result.sensitivity.low_confidence"> · 把握较低</span></td></tr>
        </tbody>
      </table>
      <p>结果供实验对照，不会保存为审核结果。实际等级以企业制度和人工确认结果为准。</p>
    </section>
  </section>
</template>
