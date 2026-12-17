<script setup>
import { computed, nextTick, ref, watch } from 'vue';
import FieldInventory from './FieldInventory.vue';
const props = defineProps({ importer: { type: Object, required: true } });
const dialog = ref();
const replacement = ref();
const s = computed(() => props.importer.session.value);
const required = computed(() => s.value?.preview?.fields.filter(field => field.required) || []);
const fieldColumns = ['table_name', 'column_name', 'column_comment', 'database_name', 'schema_name'];
const optional = computed(() => s.value?.preview?.fields.filter(field => !field.required && !fieldColumns.includes(field.key)) || []);
const dictionaryColumns = computed(() => s.value?.preview?.fields.filter(field => !field.required && fieldColumns.includes(field.key)) || []);
watch(s, async value => {
  await nextTick();
  if (value && !dialog.value.open) dialog.value.showModal();
  if (!value && dialog.value?.open) dialog.value.close();
});
function resetFields() {
  s.value.tableDefaults = {}; s.value.descriptions = {};
  s.value.preview.inventory = null;
  props.importer.invalidate();
}
function changeHeader() {
  s.value.mapping = null;
  if (s.value.preview) resetFields();
  else props.importer.invalidate();
}
function changeSheet() {
  s.value.headerRow = null; changeHeader(); props.importer.check();
}
function answerRows(group) {
  const current = s.value.answers[group.key] || {};
  const exceptions = Object.entries(current.separate || {});
  const count = group.items.length - exceptions.length;
  return [
    ...(count ? [{ index: null, label: group.items.length > 1 ? `以下回答用于 ${count} 条` : '', values: current }] : []),
    ...exceptions.map(([index, values]) => ({
      index, label: `${group.items[index].id} · ${group.items[index].text}（单独填写）`, values,
    })),
  ];
}
const body = ref();
const folded = ref(new Set());
watch(() => s.value?.preview, async () => {
  const answered = (s.value?.preview?.questions || []).filter(group => group.complete);
  folded.value = new Set(answered.map(group => group.key));
  await nextTick();
  if (body.value) body.value.scrollTop = 0;
});
</script>

<template>
  <dialog ref="dialog" id="tableImportDialog" aria-labelledby="tableImportTitle" @cancel.prevent="importer.cancel()">
    <template v-if="s">
      <header class="modal-header"><div><h2 id="tableImportTitle">核对表格，确认导入</h2><p>{{ s.file.name }} · {{ s.knowledgeBase }}</p></div><button :disabled="s.submitting" @click="importer.cancel()">关闭</button></header>
      <div class="table-import-body" ref="body">
        <p id="tableImportStatus" role="status" :class="{ error: s.error }">{{ s.message }}</p>
        <fieldset :disabled="s.submitting" class="form-grid">
          <label v-if="s.preview?.sheets.length">工作表<select id="tableImportSheet" v-model="s.sheet" @change="changeSheet"><option v-for="sheet in s.preview.sheets" :key="sheet">{{ sheet }}</option></select></label>
          <label>表头在第几行<input id="tableImportHeaderRow" v-model="s.headerRow" type="number" min="1" step="1" @input="changeHeader" /></label>
          <label v-if="s.preview">盘点期（只补原表空白）<input id="tableImportDefault_inventory_round" v-model="s.defaults.inventory_round" placeholder="例如，2026 年第四季度" @input="importer.invalidate()" /></label>
        </fieldset>
        <template v-if="s.preview">
          <section v-if="s.checked && s.preview.questions?.length" class="agent-box agent-questions">
            <h3 v-if="folded.size === s.preview.questions.length">已补齐信息，可以确认导入</h3>
            <h3 v-else>帮我核对 {{ s.preview.questions.length - folded.size }} 组信息</h3>
            <fieldset v-for="group in s.preview.questions" :key="group.key" :disabled="s.submitting">
              <legend>{{ group.items[0].id }} · {{ group.items[0].text }}{{ group.items.length > 1 ? ' 等 ' + group.items.length + ' 条' : '' }}</legend>
              <button v-if="folded.has(group.key)" type="button" @click="folded.delete(group.key)">已填写 · 查看或修改</button>
              <template v-else>
              <small>{{ group.context || '未注明来源' }}</small>
              <p v-if="group.clause">制度原文 · {{ group.clause }}</p>
              <details v-if="group.items.length > 1"><summary>查看这 {{ group.items.length }} 条，勾出需要单独填写的记录</summary>
                <label v-for="(item, index) in group.items" :key="item.id">
                  <input type="checkbox" :checked="!!s.answers[group.key]?.separate?.[index]"
                    @change="importer.answer(group, null, $event.target.checked, index)" />
                  {{ item.id }} · {{ item.text }}
                </label>
              </details>
              <div v-for="entry in answerRows(group)" :key="entry.index ?? 'common'" class="answer-row">
                <strong v-if="entry.label">{{ entry.label }}</strong>
                <div class="form-grid">
                  <label v-for="(prompt, field) in group.missing || group.conditions" :key="field">
                    {{ prompt }}
                    <select v-if="group.conditions" :value="entry.values[field] || ''"
                      @change="importer.answer(group, field, $event.target.value, entry.index)">
                      <option value="">不确定，稍后核对</option>
                      <option value="yes">是，已核实</option>
                      <option value="no">否，不符合</option>
                    </select>
                    <input v-else maxlength="200" placeholder="不清楚可留空" :value="entry.values[field]"
                      @input="importer.answer(group, field, $event.target.value, entry.index)" />
                  </label>
                </div>
              </div>
              </template>
            </fieldset>
          </section>
          <button v-if="s.agent && s.error && Object.keys(s.answers).length" @click="s.answers = {}; importer.check()">清空回答并重新检查</button>
          <details v-if="s.mapping" :open="(!s.agent && !s.preview.inventory) || s.preview.errors.some(e => !e.row)">
            <summary>核对列对应{{ s.preview.inventory ? '（已识别数据库字段清单）' : '' }}</summary>
            <fieldset :disabled="s.submitting">
            <p v-if="s.preview.inventory">核对表名、字段名和注释列。修改列对应后，需要重新填写按表补充的信息和手工描述。</p>
            <p v-else>普通清单需要编号和描述。上传数据库字段清单时，只需对应表名和字段名，再点「重新检查」。</p>
            <template v-for="(group, index) in [required, dictionaryColumns, optional]" :key="index">
            <strong v-if="index === 1 && group.length">数据库字段清单</strong>
            <div v-if="group.length" class="form-grid">
              <label v-for="field in group" :key="field.key">{{ field.key === 'inventory_round' ? '原表里的盘点期列' : field.label }}{{ field.required ? ' *' : '' }}
                <select :id="'tableImportMap_' + field.key" v-model="s.mapping[field.key]" @change="resetFields">
                  <option :value="null">未对应</option><option v-for="column in s.preview.columns" :key="column.index" :value="column.index">{{ column.label }}（第 {{ column.index + 1 }} 列）</option>
                </select>
              </label>
            </div>
            </template>
            </fieldset>
          </details>
          <FieldInventory v-if="s.preview.inventory?.groups.length" :session="s" @change="importer.invalidate()" />
          <details><summary>补充整批相同的信息（选填）</summary><div class="form-grid"><label v-for="key in ['owner', 'sharing', 'category', 'purpose', 'revision', 'source']" :key="key">{{ s.preview.fields.find(f => f.key === key)?.label || key }}<input :id="'tableImportDefault_' + key" v-model="s.defaults[key]" :disabled="s.submitting" @input="importer.invalidate()" /></label></div></details>
          <section id="tableImportResults" v-if="s.checked"><h3>检查结果</h3><p>共 {{ s.preview.total_rows }} 条 · 可导入 {{ s.preview.valid_rows }} 条 · {{ s.preview.error_count }} 个错误 · {{ s.preview.warning_count }} 个提醒</p>
            <div id="tableImportIssues">
              <p v-for="(issue, index) in s.preview.errors" :key="index" class="error">{{ issue.row ? `原表第 ${issue.row} 行` : '整表' }} · {{ issue.message }}</p>
              <details v-if="s.preview.warnings.length" :open="!s.preview.inventory && !s.agent"><summary>原表缺项和提醒（最多显示 50 条）</summary>
                <p v-for="(issue, index) in s.preview.warnings" :key="index">{{ issue.row ? `原表第 ${issue.row} 行` : '整表' }} · {{ issue.message }}</p>
              </details>
            </div>
            <div v-if="!s.preview.inventory" class="table-scroll"><table id="tableImportPreview"><thead><tr><th>原表行号</th><th v-for="field in required" :key="field.key">{{ field.label }}</th><th>缺项</th></tr></thead><tbody><tr v-for="row in s.preview.rows" :key="row.row"><td>{{ row.row }}</td><td v-for="field in required" :key="field.key">{{ row.values[field.key] }}</td><td>{{ row.missing_fields?.map(key => s.preview.fields.find(f => f.key === key)?.label || key).join('、') }}</td></tr></tbody></table></div>
          </section>
        </template>
      </div>
      <footer class="button-row"><span class="import-hint" :class="{error: s.error || (s.checked && !s.preview?.can_import)}">{{ s.checked && s.preview?.can_import && !s.error && !s.submitting ? `可导入 ${s.preview.valid_rows} 条${s.preview.warning_count ? ' · ' + s.preview.warning_count + ' 个提醒' : ''}` : s.message }}</span>
        <input ref="replacement" type="file" accept=".xlsx,.csv" hidden @change="importer.open($event.target.files[0], s.agent); $event.target.value = ''" />
        <button :disabled="s.submitting" @click="replacement.click()">换个文件</button>
        <button id="tableImportCancel" :disabled="s.submitting" @click="importer.cancel()">取消</button>
        <button id="tableImportRecheck" :class="{ primary: !s.checked && !s.checking }" :disabled="s.checking || s.submitting" @click="importer.check()">重新检查</button>
        <button id="tableImportConfirm" class="button" :class="{ primary: importer.canConfirm.value }" :disabled="!importer.canConfirm.value" @click="importer.confirm()">{{ s.submitting ? '正在导入…' : '确认导入并生成建议' }}</button>
      </footer>
    </template>
  </dialog>
</template>
