<script setup>
import { computed, inject } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import HomeView from './HomeView.vue';
import ReviewView from './ReviewView.vue';
defineProps({ importer: { type: Object, required: true }, review: { type: Object, required: true } });
const ws = inject(workspaceKey);
const { state, batch } = ws;
const step = computed(() => batch.value
  ? (batch.value.reviewed === batch.value.total ? 3 : 2)
  : (state.view === 'review' ? 2 : 1));
</script>
<template>
  <section class="classification-workspace">
    <header class="flow-heading"><div><p class="eyebrow">本次分级</p><h1>把清单传进来，核对好，再带走结果。</h1><p>上传、分类分级、人工核对和导出，都在这里完成。</p></div>
      <button v-if="state.view === 'review' || batch" @click="ws.navigate('home', '')">上传另一份清单</button>
    </header>
    <ol class="flow-progress" aria-label="分级流程">
      <li v-for="(title, index) in ['上传清单', '分类分级与核对', '保存并导出']" :key="title" :aria-current="step === index + 1 ? 'step' : undefined" :class="{ complete: step > index + 1 }"><span>{{ index + 1 }}</span><strong>{{ title }}</strong><small>{{ ['核对表格和企业制度', '查看建议，确认类别和等级', '保存本期结果，下载回填'][index] }}</small></li>
    </ol>
    <HomeView v-if="state.view === 'home' && !batch" :importer="importer" />
    <ReviewView v-else :review="review" />
  </section>
</template>

