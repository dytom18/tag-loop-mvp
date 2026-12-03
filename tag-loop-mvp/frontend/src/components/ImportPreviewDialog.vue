<script setup>
import { computed, nextTick, ref, watch } from 'vue';
const props = defineProps({ importer: { type: Object, required: true } });
const dialog = ref();
const replacement = ref();
const s = computed(() => props.importer.session.value);
const required = computed(() => s.value?.preview?.fields.filter(field => field.required) || []);
const optional = computed(() => s.value?.preview?.fields.filter(field => !field.required) || []);
watch(s, async value => {
  await nextTick();
  if (value && !dialog.value.open) dialog.value.showModal();
  if (!value && dialog.value?.open) dialog.value.close();
});
function changeHeader() { s.value.mapping = null; props.importer.invalidate(); }
function changeSheet() {
  s.value.headerRow = null; s.value.mapping = null; props.importer.invalidate(); props.importer.check();
}
</script>

<template>
  <dialog ref="dialog" id="tableImportDialog" aria-labelledby="tableImportTitle" @cancel.prevent="importer.cancel()">
    <template v-if="s">
      <header class="modal-header"><div><h2 id="tableImportTitle">核对表格字段和缺项</h2><p>{{ s.file.name }} · {{ s.knowledgeBase }}</p></div><button :disabled="s.submitting" @click="importer.cancel()">关闭</button></header>
      <div class="table-import-body">
        <p id="tableImportStatus" role="status" :class="{ error: s.error }">{{ s.message }}</p>
        <fieldset :disabled="s.submitting" class="form-grid">
          <label v-if="s.preview?.sheets.length">工作表<select id="tableImportSheet" v-model="s.sheet" @change="changeSheet"><option v-for="sheet in s.preview.sheets" :key="sheet">{{ sheet }}</option></select></label>
          <label>表头在第几行<input id="tableImportHeaderRow" v-model="s.headerRow" type="number" min="1" step="1" @input="changeHeader" /></label>
        </fieldset>
        <template v-if="s.preview">
          <fieldset v-if="s.mapping" :disabled="s.submitting">
            <legend>对应表格列</legend>
            <div v-for="group in [required, optional]" :key="group === required ? 'required' : 'optional'" class="form-grid">
              <label v-for="field in group" :key="field.key">{{ field.label }}{{ field.required ? ' *' : '' }}
                <select :id="'tableImportMap_' + field.key" v-model="s.mapping[field.key]" @change="importer.invalidate()">
                  <option :value="null">未对应</option><option v-for="column in s.preview.columns" :key="column.index" :value="column.index">{{ column.label }}（第 {{ column.index + 1 }} 列）</option>
                </select>
              </label>
            </div>
          </fieldset>
          <details><summary>整批相同的信息</summary><div class="form-grid"><label v-for="key in ['inventory_round', 'owner', 'sharing', 'category', 'purpose', 'revision', 'source']" :key="key">{{ s.preview.fields.find(f => f.key === key)?.label || key }}<input :id="'tableImportDefault_' + key" v-model="s.defaults[key]" :disabled="s.submitting" @input="importer.invalidate()" /></label></div></details>
          <section id="tableImportResults" v-if="s.checked"><h3>检查结果</h3><p>共 {{ s.preview.total_rows }} 条 · 可导入 {{ s.preview.valid_rows }} 条 · {{ s.preview.error_count }} 个错误 · {{ s.preview.warning_count }} 个提醒</p>
            <div id="tableImportIssues"><p v-for="(issue, index) in [...s.preview.errors, ...s.preview.warnings]" :key="index">{{ issue.row ? `原表第 ${issue.row} 行` : '整表' }} · {{ issue.message }}</p></div>
            <div class="table-scroll"><table id="tableImportPreview"><thead><tr><th>原表行号</th><th v-for="field in required" :key="field.key">{{ field.label }}</th><th>缺项</th></tr></thead><tbody><tr v-for="row in s.preview.rows" :key="row.row"><td>{{ row.row }}</td><td v-for="field in required" :key="field.key">{{ row.values[field.key] }}</td><td>{{ row.missing_fields?.join('、') }}</td></tr></tbody></table></div>
          </section>
        </template>
      </div>
      <footer class="button-row"><input ref="replacement" type="file" accept=".xlsx,.csv" hidden @change="importer.open($event.target.files[0]); $event.target.value = ''" /><button :disabled="s.submitting" @click="replacement.click()">换个文件</button><button id="tableImportCancel" :disabled="s.submitting" @click="importer.cancel()">取消</button><button id="tableImportRecheck" :disabled="s.checking || s.submitting" @click="importer.check()">重新检查</button><button id="tableImportConfirm" class="button primary" :disabled="!importer.canConfirm.value" @click="importer.confirm()">{{ s.submitting ? '正在导入…' : '确认导入并生成建议' }}</button></footer>
    </template>
  </dialog>
</template>
