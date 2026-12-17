<script setup>
import { computed, ref, watch } from 'vue';

const props = defineProps({ session: { type: Object, required: true } });
const emit = defineEmits(['change']);
const inventory = computed(() => props.session.preview.inventory);
const selection = ref(inventory.value.groups[0].key);
const table = computed(() => inventory.value.groups.find(g => g.key === selection.value) || inventory.value.groups[0]);
const groupFields = [
  { key: 'owner', id: 'inventoryOwner', label: '责任部门', example: '客服部' },
  { key: 'purpose', id: 'inventoryPurpose', label: '业务用途', example: '售后回访' },
  { key: 'sharing', id: 'inventorySharing', label: '共享范围', example: '内部' },
];
const origin = { original: '原表描述', comment: '原表注释', suggested: '按字段名建议', edited: '手动补充', unknown: '待补描述' };
const missing = computed(() => inventory.value.entries.filter(e => e.origin === 'unknown'));
const gaps = computed(() => Object.entries(inventory.value.missing_counts || {})
  .map(([key, n]) => (props.session.preview.fields.find(f => f.key === key)?.label || key) + '缺 ' + n + ' 项'));
const mode = ref(missing.value.length ? 'missing' : 'table');
const page = ref(1);
const size = 8;
const results = computed(() => {
  if (mode.value === 'missing') return missing.value;
  if (mode.value === 'table') return inventory.value.entries.filter(row => row.group === table.value.key);
  return inventory.value.entries;
});
const pages = computed(() => Math.max(1, Math.ceil(results.value.length / size)));
const shown = computed(() => results.value.slice((page.value - 1) * size, page.value * size));
watch(inventory, value => {
  if (!value) return;
  if (!value.groups.some(g => g.key === selection.value)) selection.value = value.groups[0]?.key;
  if (missing.value.length) mode.value = 'missing';
  else if (mode.value === 'missing') mode.value = 'all';
  page.value = Math.min(page.value, pages.value);
});
watch([selection, mode], () => { page.value = 1; });

function fill(key, value) {
  const shared = props.session.tableDefaults;
  const id = table.value.key;
  shared[id] ??= {};
  shared[id][key] = value;
  emit('change');
}
function edit(row, value) {
  props.session.descriptions[row.row] = value;
  emit('change');
}
</script>

<template>
  <section class="field-inventory" aria-label="整理数据库字段清单">
    <fieldset :disabled="session.submitting">
      <legend>按表补充 · {{ inventory.groups.length }} 张表，{{ inventory.entries.length }} 个字段</legend>
      <p>每张表只填一次，只补原表的空白。不同字段用途不一样时，可以先留空。</p>
      <div class="form-grid">
        <label>选择数据表
          <select id="inventoryTable" v-model="selection" @change="mode = 'table'">
            <option v-for="g in inventory.groups" :key="g.key" :value="g.key">{{ g.label }}（{{ g.count }} 项）</option>
          </select>
        </label>
        <label v-for="field in groupFields" :key="field.key">
          {{ field.label }} · {{ table.blank[field.key] ? '可补 ' + table.blank[field.key] + ' 项' : '已填全' }}
          <input :id="field.id" :value="session.tableDefaults[table.key]?.[field.key] || ''"
                 :disabled="!table.blank[field.key]" maxlength="500"
                 :placeholder="session.defaults[field.key] || ('例如，' + field.example)"
                 @input="fill(field.key, $event.target.value)" />
        </label>
      </div>
    </fieldset>
    <div class="button-row">
      <h3>核对字段描述</h3>
      <button type="button" :aria-pressed="mode === 'missing'" :disabled="!missing.length" @click="mode = 'missing'">待补描述（{{ missing.length }}）</button>
      <button type="button" :aria-pressed="mode === 'table'" @click="mode = 'table'">当前表（{{ table.count }}）</button>
      <button type="button" :aria-pressed="mode === 'all'" @click="mode = 'all'">全部字段（{{ inventory.entries.length }}）</button>
    </div>
    <p>{{ mode === 'missing' ? '下方汇总了所有表的待补字段，请按资产编号核对所属表，填入真实含义。' : '优先使用原表描述和注释。请核对系统建议，不合适的可以直接改。' }}改完点「重新检查」。</p>
    <p v-if="session.checked && gaps.length" class="gaps">{{ gaps.join('，') }}。这些可留到导入后逐条核对，缺项的记录不能批量确认或沿用。</p>
    <div class="table-scroll">
      <table id="tableImportPreview">
        <thead><tr><th>原行</th><th>字段 / 资产编号</th><th>导入后的描述</th><th>部门 · 用途 · 共享范围</th></tr></thead>
        <tbody><tr v-for="row in shown" :key="row.row">
          <td>{{ row.row }}</td>
          <td><strong>{{ row.field }}</strong><small>{{ row.external_id }}</small><small v-if="row.asset_path !== row.external_id">{{ row.asset_path }}</small></td>
          <td>
            <template v-if="['original','comment'].includes(row.origin)">{{ row.description }}</template>
            <input v-else :aria-label="'第 ' + row.row + ' 行 ' + row.field + ' 的描述'" :data-field-row="row.row"
                   :disabled="session.submitting" maxlength="500" placeholder="请填写字段含义"
                   :value="session.descriptions[row.row] ?? row.description" @input="edit(row, $event.target.value)" />
            <small>{{ session.descriptions[row.row]?.trim() ? '手动补充' : origin[row.origin] }}</small>
          </td>
          <td>{{ session.checked ? [row.owner, row.purpose, row.sharing].map(v => v || '未填').join(' · ') : '重新检查后更新' }}</td>
        </tr></tbody>
      </table>
    </div>
    <div v-if="pages > 1" class="button-row">
      <button type="button" :disabled="page === 1" @click="page--">上一页</button>
      <span>第 {{ page }} / {{ pages }} 页</span>
      <button type="button" :disabled="page === pages" @click="page++">下一页</button>
    </div>
  </section>
</template>

<style scoped>
.field-inventory p { margin: 6px 0 10px; font-size: 14px; }
.field-inventory .form-grid { margin: 8px 0 0; }
.field-inventory legend { color: var(--dark); font-weight: 650; }
.field-inventory fieldset { background: #f5faf9; }
.field-inventory h3 { margin-right: auto; }
.field-inventory [aria-pressed] { padding: 6px 12px; }
.field-inventory [aria-pressed=true] { color: var(--dark); background: var(--wash); border-color: var(--accent); }
.field-inventory table { min-width: 630px; }
.field-inventory th:first-child { width: 62px; }
.field-inventory th:nth-child(2) { width: 28%; }
.field-inventory th:nth-child(3) { width: 34%; }
.field-inventory td { overflow-wrap: anywhere; }
.field-inventory small { display: block; color: var(--muted); margin-top: 3px; }
.field-inventory .gaps { padding: 8px 12px; background: #f2f6f6; border-radius: 6px; }
</style>
