import { computed, markRaw, ref } from 'vue';
import { request } from '../api/client.js';

export function useTableImport(getKb, onImported, notify) {
  const session = ref(null);
  let controller;
  const canConfirm = computed(() => {
    const s = session.value;
    return !!s && s.checked && !s.checking && !s.submitting && !s.error &&
      s.preview?.can_import === true && s.knowledgeBase === getKb();
  });
  function form(s) {
    const data = new FormData();
    data.append('file', s.file); data.append('knowledge_base', s.knowledgeBase);
    if (s.agent) {
      data.append('agent', '1');
      data.append('answers', JSON.stringify(s.answers));
    }
    if (s.sheet !== null) data.append('sheet', s.sheet);
    if (s.headerRow !== null) data.append('header_row', String(s.headerRow));
    if (s.mapping !== null) data.append('mapping', JSON.stringify(s.mapping));
    if (Object.keys(s.tableDefaults).length) data.append('table_defaults', JSON.stringify(s.tableDefaults));
    if (Object.keys(s.descriptions).length) data.append('descriptions', JSON.stringify(s.descriptions));
    data.append('defaults', JSON.stringify(s.defaults)); return data;
  }
  function cancel() {
    if (session.value?.submitting) return;
    controller?.abort(); session.value = null;
  }
  function invalidate() {
    const s = session.value;
    if (!s || s.submitting) return;
    controller?.abort(); s.version++; s.checked = false; s.checking = false;
    s.answers = {}; s.factsChanged = false;
    s.error = false; s.message = '设置已修改，请重新检查。';
  }
  function applyPreview(s, preview) {
    s.preview = preview; s.sheet = preview.sheet; s.headerRow = preview.header_row;
    s.mapping = { ...preview.mapping }; s.checked = true; s.factsChanged = false;
  }
  function answer(group, field, value, index = null) {
    const s = session.value;
    if (!s || s.submitting || !s.checked) return;
    const current = s.answers[group.key] ??= {};
    if (index === null) current[field] = value;
    else {
      const separate = current.separate ??= {};
      if (field !== null) separate[index][field] = value;
      else if (value) separate[index] = {};
      else delete separate[index];
    }
    if (!group.missing) return;
    s.factsChanged = true;
    // A changed purpose or category can invalidate a later policy question.
    if (!s.preview.questions.some(q => q.conditions)) return;
    const ids = new Set(group.items.map(item => item.id));
    s.preview.questions = s.preview.questions.filter(q => {
      if (!q.conditions || !q.items.some(item => ids.has(item.id))) return true;
      delete s.answers[q.key];
      return false;
    });
  }
  async function check() {
    const s = session.value;
    if (!s || s.submitting || s.checking || s.knowledgeBase !== getKb()) return;
    if (s.headerRow !== null && (!Number.isInteger(Number(s.headerRow)) || Number(s.headerRow) < 1)) {
      s.error = true; s.message = '表头行请填写正整数'; return;
    }
    const version = ++s.version;
    controller?.abort(); controller = new AbortController();
    const current = () => session.value === s && s.version === version && s.knowledgeBase === getKb();
    s.checking = true; s.checked = false; s.error = false; s.message = '正在检查表格…';
    try {
      const preview = await request('/api/batches/preview', { method: 'POST', body: form(s), signal: controller.signal });
      if (!current()) return;
      applyPreview(s, preview);
      const missing = preview.inventory?.entries.filter(row => row.origin === 'unknown').length;
      s.message = missing ? `还有 ${missing} 个字段没看懂，请补上描述再重新检查。`
        : preview.questions?.length ? '请核对下面的问题。不确定的可以先跳过，导入后逐条核对。'
        : preview.can_import ? '检查完成，可以确认导入。' : '请修正标出的错误后重新检查。';
      return version;
    } catch (error) {
      if (!current() || error.name === 'AbortError') return;
      if (error.payload?.preview) applyPreview(s, error.payload.preview);
      s.error = true; s.message = error.message;
    } finally { if (current()) s.checking = false; }
  }
  async function open(file, agent = false) {
    if (!file || session.value?.submitting) return;
    cancel();
    if (!/\.(xlsx|csv)$/i.test(file.name)) { notify('请选择 .xlsx 或 CSV 表格', true); return; }
    session.value = {
      file: markRaw(file), knowledgeBase: getKb(), sheet: null, headerRow: null, mapping: null, agent, answers: {}, factsChanged: false,
      tableDefaults: {}, descriptions: {},
      defaults: { inventory_round: new Date().toLocaleDateString('sv-SE') }, preview: null,
      checking: false, checked: false, submitting: false, error: false, message: '', version: 0,
    };
    const current = session.value;
    const checkedVersion = await check();
    if (agent && session.value === current && checkedVersion === current.version && canConfirm.value && !current.preview.warning_count &&
        !current.preview.questions?.length && current.preview.sheets.length <= 1 && !current.preview.inventory) {
      await confirm();
    }
  }
  async function confirm() {
    if (!canConfirm.value || session.value.knowledgeBase !== getKb()) return;
    const s = session.value;
    if (s.factsChanged) {
      const previous = new Set(s.preview.questions.map(q => q.key));
      const checkedVersion = await check();
      if (session.value !== s || checkedVersion !== s.version || !canConfirm.value) return;
      const followUps = s.preview.questions.filter(q => q.conditions && !previous.has(q.key));
      if (followUps.length) {
        s.preview.questions = [...followUps, ...s.preview.questions.filter(q => previous.has(q.key))];
        s.message = '根据你补的信息，还有制度条件需要确认。请先看最上面的问题。';
        return;
      }
    }
    s.submitting = true; s.message = '正在提交这批表格…';
    try {
      const result = await request('/api/batches/import', { method: 'POST', body: form(s) });
      session.value = null;
      if (s.knowledgeBase === getKb()) await onImported(result);
      else notify(`已导入知识库「${s.knowledgeBase}」，请从该库打开批次`);
    } catch (error) {
      if (session.value === s) {
        s.submitting = false; s.checked = false;
        if (error.payload?.preview) applyPreview(s, error.payload.preview);
        s.error = true; s.message = error.message;
      } else notify(error.message, true);
    }
  }
  return { session, canConfirm, open, cancel, invalidate, answer, check, confirm };
}
