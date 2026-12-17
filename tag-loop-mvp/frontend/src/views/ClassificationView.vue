<script setup>
import { computed, inject } from 'vue';
import { workspaceKey } from '../stores/workspace.js';
import HomeView from './HomeView.vue';
import ReviewView from './ReviewView.vue';
import Icon from '../components/Icon.vue';
defineProps({ importer: { type: Object, required: true }, review: { type: Object, required: true } });
const { state, batch, navigate } = inject(workspaceKey);
const step = computed(() => batch.value
  ? (batch.value.reviewed === batch.value.total ? 3 : 2)
  : (state.view === 'review' ? 2 : 1));
</script>
<template>
  <section class="classification-workspace">
    <header class="flow-heading">
      <h1>{{ ['数据分类分级', '核对分级建议', '保存并导出'][step - 1] }}</h1>
      <ol v-if="batch || step === 1" class="flow-progress" aria-label="分级流程">
        <li v-for="(title, index) in ['上传清单', '分类分级与核对', '保存并导出']" :key="title"
            :aria-current="step === index + 1 ? 'step' : undefined" :class="{ complete: step > index + 1 }">
          <span><Icon v-if="step > index + 1" name="check" :size="16" /><template v-else>{{ index + 1 }}</template></span>{{ title }}
        </li>
      </ol>
      <button v-if="step !== 1" @click="navigate('home', '')">返回清单首页</button>
    </header>
    <HomeView v-if="step === 1" :importer="importer" />
    <ReviewView v-else :review="review" />
  </section>
</template>
