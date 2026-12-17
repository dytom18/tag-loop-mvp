<script setup>
import { computed, inject, onUnmounted, ref, watch } from 'vue';
import { request } from '../api/client.js';
import { workspaceKey } from '../stores/workspace.js';

const props = defineProps({ record: Object });
const ws = inject(workspaceKey);
const selected = ref(ws.state.kb);
const kb = computed(() => props.record ? props.record.knowledge_base || ws.state.kb : selected.value);
const fields = { category: '类别', purpose: '用途', owner: '责任部门', sharing: '共享范围' };
const profiles = { general: '通用', crm: 'CRM', hr: '人事', fin: '财务' };
const outcomes = { needs_info: '还缺信息，请补充后再查', conflict: '依据有冲突，请人工核对', manual: '依据不足，请人工判断' };
const text = ref('');
const facts = ref({});
const applied = new Map();
const chosen = ref([]);
const questions = ref({});
const result = ref(null);
const headline = computed(() => {
  const data = result.value;
  if (!data) return '';
  if (data.suggestion) return '按规则可参考 ' + data.suggestion + '，请人工确认';
  const count = Object.keys(data.hints || {}).length;
  if (count) return count === Object.keys(data.questions || {}).length
    ? '信息已找到，请核对后带入' : '请核对找到的信息，再补充剩余内容';
  return outcomes[data.status];
});
const error = ref('');
const busy = ref(false);
let controller;

function clear() {
  controller?.abort();
  controller = null;
  busy.value = false;
  error.value = '';
  result.value = null;
}
watch([kb, () => props.record?.id], () => {
  clear();
  text.value = '';
  facts.value = {};
  applied.clear();
  questions.value = {};
}, { flush: 'sync' });
watch(text, () => {
  clear();
  for (const [key, value] of applied) {
    if (facts.value[key] === value) delete facts.value[key];
  }
  applied.clear();
}, { flush: 'sync' });
watch(facts, clear, { deep: true, flush: 'sync' });
onUnmounted(clear);

function applyHints() {
  const hints = result.value?.hints || {};
  const next = { ...facts.value };
  for (const key of chosen.value) {
    if (!hints[key] || !fields[key]) continue;
    next[key] = hints[key].value;
    applied.set(key, next[key]);
  }
  facts.value = next;
}

function fullExample() {
  text.value = '客户联系邮箱，用于售后回访，由客服部负责，仅限内部使用';
  facts.value = {};
}

function example() {
  text.value = '客户联系邮箱';
  facts.value = { category: '电子邮箱', owner: '客服部', sharing: '内部' };
}

async function run() {
  if (busy.value) return;
  clear();
  const active = new AbortController();
  controller = active;
  busy.value = true;
  const body = { knowledge_base: kb.value };
  if (props.record) body.record_id = props.record.id;
  else body.text = text.value.trim();
  if (Object.keys(facts.value).length) body.facts = facts.value;
  try {
    const response = await request('/api/experiments/investigate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body), signal: active.signal,
    });
    if (active.signal.aborted) return;
    result.value = response.result;
    chosen.value = Object.keys(result.value.hints || {});
    questions.value = { ...questions.value, ...result.value.questions };
  } catch (failure) {
    if (!active.signal.aborted) error.value = failure.message;
  } finally {
    if (!active.signal.aborted) busy.value = false;
  }
}
</script>

<template>
  <section :class="['investigation', record ? 'inline-check' : 'panel']" aria-label="AI 调查助手">
    <template v-if="!record">
      <h2>AI 调查助手 <small>实验</small></h2>
      <p>看看本库制度怎么写、以前怎么审。缺什么就问你，试算不会改动审核记录。</p>
      <label>查哪个知识库？
        <select v-model="selected"><option v-for="name in ws.knowledgeBases.value" :key="name">{{ name }}</option></select>
      </label>
      <label>你想查哪条数据？
        <textarea v-model="text" rows="2" maxlength="4000" placeholder="例如，客户联系邮箱" />
      </label>
    </template>
    <div v-if="!record || Object.keys(questions).length" class="facts">
      <label v-for="(label, key) in (record ? questions : fields)" :key="key">
        {{ label }}
        <input v-model.trim="facts[key]" :name="key" maxlength="200" :placeholder="key === 'purpose' ? '例如，客服售后回访' : '不确定可以先留空'" />
      </label>
    </div>
    <div class="button-row">
      <button type="button" data-investigate :class="{ primary: !record }"
              :disabled="busy || (!record && !text.trim())" @click="run">
        {{ busy ? '正在查证…' : record ? '帮我查依据（实验）' : '开始调查' }}
      </button>
      <button v-if="busy" type="button" class="text-action" @click="clear">取消等待</button>
      <template v-else-if="!record">
        <button type="button" class="text-action" @click="fullExample">试试从一句话提取信息</button>
        <button type="button" class="text-action" @click="example">填入缺少用途的 CRM 示例</button>
      </template>
      <button v-else-if="result" type="button" class="text-action" @click="clear">收起结果</button>
      <small v-if="record">只查本库，不改审核结果</small>
    </div>
    <p v-if="busy" role="status">正在查本库制度和案例。第一次加载模型可能需要多等一会儿。</p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <div v-if="result" class="findings" aria-live="polite">
      <small v-if="record">原机器建议 {{ result.baseline || (record.governance?.inherited_from_batch ? '本期沿用上次结果' : '无') }} · {{ kb }}</small>
      <h3>{{ headline }}</h3>
      <fieldset v-if="Object.keys(result.hints || {}).length" class="hints">
        <legend>我从描述里找到了这些信息</legend>
        <p>对照原句，去掉不合适的项。带入后可以改，再点上面的调查按钮核对制度。</p>
        <label v-for="(hint, key) in result.hints" :key="key">
          <input v-model="chosen" type="checkbox" :value="key" />
          <span><strong>{{ fields[key] }} · {{ hint.value }}</strong><small>原句「{{ hint.quote }}」</small></span>
        </label>
        <button type="button" data-apply-hints :disabled="!chosen.length" @click="applyHints">确认带入 {{ chosen.length }} 项</button>
      </fieldset>
      <template v-for="(question, key) in result.questions" :key="key">
        <p v-if="!result.hints?.[key]">请补充{{ fields[key] }}。{{ question }}</p>
      </template>
      <p v-for="(check, index) in result.checks" :key="index" :class="{ caution: check.state !== 'stated' }">
        <strong>{{ { stated: '已提到', unknown: '待核实', conflict: '有冲突' }[check.state] }}</strong> · {{ check.message }}
      </p>
      <p v-for="warning in result.warnings" :key="warning" class="caution">{{ warning }}</p>
      <blockquote v-if="result.candidate">
        <strong>可能相关的条款 · {{ result.candidate.title }} {{ result.candidate.version }}</strong>
        <p>{{ result.candidate.text }}</p>
        <small>{{ result.candidate.source }} · 这条规则针对「{{ result.candidate.category }} / {{ result.candidate.sharing }}」。确认条件前，先不定级。</small>
      </blockquote>
      <blockquote v-if="result.rule">
        <strong>按申报类别查到 · {{ result.rule.title }} {{ result.rule.version }}</strong>
        <p>{{ result.rule.text }}</p>
        <small v-if="result.rule.protection">{{ result.rule.protection }}</small>
      </blockquote>
      <blockquote v-if="result.scan_rule" class="scan-rule">
        <strong>按扫描类别查到 · {{ result.scan_rule.title }} {{ result.scan_rule.version }}</strong>
        <p>{{ result.scan_rule.text }}</p>
        <small>{{ result.scan_rule.protection }}</small>
      </blockquote>
      <p v-for="item in result.models" :key="item.profile">
        {{ profiles[item.profile] }} 模型认为是「{{ item.business_category.label }}」 · {{ item.sensitivity.label }}
        <small v-if="item.business_category.low_confidence || item.sensitivity.low_confidence">（把握较低）</small>
      </p>
      <article v-for="item in result.cases" :key="item.id">
        <strong>历史 #{{ item.id }} · {{ item.external_id }} {{ item.text }} · {{ item.label }}</strong>
        <p>{{ item.note || '当时没有填写理由' }}</p>
        <small v-if="item.same.length">相同项 · {{ item.same.join('、') }}</small>
        <p v-for="change in [...item.changes, ...item.pending]" :key="change">{{ change }}</p>
      </article>
      <details v-if="result.policies?.length">
        <summary>查看检索到的制度段落（{{ result.policies.length }}）</summary>
        <blockquote v-for="(policy, index) in result.policies" :key="index">
          <strong>{{ policy.title }} {{ policy.version }}</strong><p class="preserve">{{ policy.text }}</p>
        </blockquote>
      </details>
      <small v-if="result.workflow">调查方式 · {{ result.workflow === 'langgraph' ? 'LangGraph 安排查证步骤' : '本地程序安排查证步骤' }}</small>
      <ol><li v-for="step in result.steps" :key="step.tool">{{ step.detail }} <small>{{ step.by }}</small></li></ol>
      <small v-for="item in result.models" :key="'v-' + item.profile">{{ profiles[item.profile] }} 模型版本 {{ item.model_version }} </small>
    </div>
  </section>
</template>

<style scoped>
.investigation { display: grid; gap: 12px; margin-bottom: 18px; min-width: 0; }
.inline-check { margin: 14px 0; }
.investigation p { margin: 4px 0; }
.investigation small { font-size: 13px; color: var(--muted); font-weight: 400; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(190px, 100%), 1fr)); gap: 12px; }
.findings { background: #f6fafa; padding: 16px; border: 1px solid var(--line); border-radius: 10px; overflow-wrap: anywhere; }
.findings h3 { margin: 4px 0 8px; }
.findings .caution { color: #8a5012; }
.hints { min-width: 0; margin: 12px 0; padding: 12px; border: 1px solid var(--line); background: white; border-radius: 8px; }
.hints legend { color: var(--dark); font-weight: 600; }
.hints label { flex-direction: row; align-items: baseline; padding: 8px 0; gap: 10px; }
.hints input { width: 16px; height: 16px; flex: none; accent-color: var(--accent); }
.hints small { display: block; }
.hints button { margin-top: 6px; }
.findings blockquote, .findings article { margin: 12px 0; padding: 8px 12px; background: white; border-left: 3px solid var(--accent); }
.findings .scan-rule { border-left-color: #b3731c; }
.findings ol { margin: 12px 0 0; padding: 12px 0 0 20px; font-size: 14px; border-top: 1px solid var(--line); }
</style>
