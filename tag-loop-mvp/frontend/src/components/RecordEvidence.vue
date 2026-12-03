<script setup>
defineProps({ record: { type: Object, required: true } });
</script>
<template>
  <section v-if="record.fusion?.model_votes?.length" class="review-section"><h3>模型意见</h3><p v-for="vote in record.fusion.model_votes" :key="vote.engine_id"><strong>{{ vote.engine_id === 'neural' ? '本库 BGE 分类器' : vote.engine_id === 'jev' ? 'JEV 本地判断' : vote.engine }}</strong> · {{ vote.label }} · {{ Math.round((vote.confidence || 0) * 100) }}%</p></section>
  <section class="review-section"><h3>制度依据</h3>
    <article v-for="(item, index) in (record.fusion?.rag?.items || record.rag?.items || []).filter(item => item.kind === 'policy')" :key="index"><strong>{{ item.metadata?.title }} · {{ item.metadata?.version }}</strong><p class="preserve">{{ item.text }}</p></article>
    <p v-if="!(record.fusion?.rag?.items || record.rag?.items || []).some(item => item.kind === 'policy')">暂无制度片段，请人工核对适用条款。</p>
  </section>
  <section class="review-section"><h3>判断线索和敏感信息</h3><div class="evidence-list"><span v-for="item in record.evidence || []" :key="item.name" class="evidence-pill">{{ item.name }} · {{ item.suggested_label }}</span><span v-for="(item, index) in record.entities || []" :key="index" class="evidence-pill">{{ item.label }} · {{ item.value }}</span></div><p>{{ record.fusion?.review_reasons?.join('；') }}</p><p v-if="record.analysis_error" class="error">{{ record.analysis_error }}</p></section>
</template>
