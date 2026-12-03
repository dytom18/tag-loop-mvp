import { mount } from '@vue/test-utils';
import { nextTick } from 'vue';
import { beforeEach, expect, it, vi } from 'vitest';
import ImportPreviewDialog from '../src/components/ImportPreviewDialog.vue';
import { useTableImport } from '../src/composables/useTableImport.js';
import { request } from '../src/api/client.js';
vi.mock('../src/api/client.js', () => ({ request: vi.fn() }));
beforeEach(() => {
  vi.clearAllMocks();
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
});
async function setup() {
  request.mockResolvedValue({ sheet: null, sheets: [], header_row: 1, mapping: { external_id: 0 },
    fields: [{ key: 'external_id', label: '资产编号', required: true }], columns: [{ index: 0, label: '<img src=x>' }],
    rows: [{ row: 72, values: { external_id: '<script>坏编号</script>' }, missing_fields: [] }],
    total_rows: 71, valid_rows: 70, error_count: 1, warning_count: 0, can_import: false,
    errors: [{ row: 72, message: '<img src=x onerror=alert(1)>' }], warnings: [],
  });
  const importer = useTableImport(() => 'CRM', vi.fn(), vi.fn());
  const wrapper = mount(ImportPreviewDialog, { props: { importer } });
  await importer.open(new File(['编号'], '样本.csv')); await nextTick();
  return { importer, wrapper };
}
it('原表内容作为文本显示，预览之外的错误仍显示原表行号', async () => {
  const { wrapper } = await setup();
  expect(wrapper.find('#tableImportIssues').text()).toContain('原表第 72 行');
  expect(wrapper.find('#tableImportIssues').text()).toContain('<img');
  expect(wrapper.findAll('img, script')).toHaveLength(0);
  expect(wrapper.find('#tableImportConfirm').element.disabled).toBe(true);
  wrapper.unmount();
});
it('改变表头后清空映射可以正常重绘，且取消关闭对话框', async () => {
  const { wrapper, importer } = await setup();
  await wrapper.find('#tableImportHeaderRow').setValue('3');
  expect(importer.session.value.mapping).toBeNull();
  expect(wrapper.find('#tableImportConfirm').element.disabled).toBe(true);
  await wrapper.find('#tableImportCancel').trigger('click'); await nextTick();
  expect(wrapper.find('dialog').element.open).toBe(false);
  wrapper.unmount();
});
