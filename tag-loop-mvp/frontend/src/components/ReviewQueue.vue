<script setup>
const props = defineProps({ review: { type: Object, required: true } });
const { queue, selectedId, selected, filter } = props.review;
</script>
<template>
  <aside class="queue-panel"><p>共 {{ queue.total }} 条 · 第 {{ filter.page }} / {{ queue.pages }} 页</p>
    <div class="queue-list"><article v-for="item in queue.items" :key="item.id" class="queue-item" :class="{ 'is-selected': item.id === selectedId }">
      <input v-if="filter.status === 'bulk'" type="checkbox" :aria-label="'选择 ' + item.external_id" :checked="selected.has(item.id)" :disabled="!item.bulk_review_token || review.hasDraft(item.id) || review.bulkSaving.value" @change="review.toggle(item.id, $event.target.checked)" />
      <button class="queue-record" type="button" :data-record-id="item.id" @click="review.select(item.id)">
        <strong>{{ item.external_id || '#' + item.id }}</strong>
        <span>{{ item.text }}</span>
        <small v-if="filter.status === 'bulk' && review.hasDraft(item.id)">有草稿，需单独保存</small>
        <small v-else>{{ item.human_label || item.machine_label || '待生成建议' }} · {{ item.reviewed ? '已确认' : ({ P0: '优先核对', P1: '需要核对', P2: '常规' })[item.priority_level] || '待确认' }}</small>
      </button>
    </article></div>
    <p v-if="!queue.items.length" class="empty-state">当前筛选下没有记录。</p>
    <div v-if="queue.pages > 1" class="button-row"><button :disabled="filter.page <= 1" @click="filter.page--; review.loadQueue({ selectFirst: true })">上一页</button><button :disabled="filter.page >= queue.pages" @click="filter.page++; review.loadQueue({ selectFirst: true })">下一页</button></div>
  </aside>
</template>
