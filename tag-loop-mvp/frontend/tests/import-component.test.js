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
async function setup(agent = false) {
  request.mockResolvedValue({ sheet: null, sheets: [], header_row: 1, mapping: { external_id: 0 },
    fields: [{ key: 'external_id', label: '资产编号', required: true }], columns: [{ index: 0, label: '<img src=x>' }],
    rows: [{ row: 72, values: { external_id: '<script>坏编号</script>' }, missing_fields: [] }],
    total_rows: 71, valid_rows: 70, error_count: 1, warning_count: 0, can_import: false,
    errors: [{ row: 72, message: '<img src=x onerror=alert(1)>' }], warnings: [],
  });
  const importer = useTableImport(() => 'CRM', vi.fn(), vi.fn());
  const wrapper = mount(ImportPreviewDialog, { props: { importer } });
  await importer.open(new File(['编号'], '样本.csv'), agent); await nextTick();
  return { importer, wrapper };
}
it('换个文件保留助手模式，清除旧表的答案', async () => {
  const { importer, wrapper } = await setup(true);
  importer.session.value.answers = { old: { approval:'yes' } };
  const input = wrapper.get('input[type="file"]');
  Object.defineProperty(input.element, 'files', { value: [new File(['新表'], '新表.xlsx')] });
  await input.trigger('change');
  const body = request.mock.calls.at(-1)[1].body;
  expect(body.get('agent')).toBe('1');
  expect(body.get('answers')).toBe('{}');
  wrapper.unmount();
});
it('原表内容作为文本显示，预览之外的错误仍显示原表行号', async () => {
  const { wrapper } = await setup();
  expect(wrapper.find('#tableImportIssues').text()).toContain('原表第 72 行');
  expect(wrapper.find('#tableImportIssues').text()).toContain('<img');
  expect(wrapper.findAll('img, script')).toHaveLength(0);
  expect(wrapper.find('#tableImportConfirm').element.disabled).toBe(true);
  wrapper.unmount();
});

it('整组补充后先追问新出现的制度条件，例外行不使用整组回答', async () => {
  const { wrapper, importer } = await setup();
  const base = { ...importer.session.value.preview, can_import: true, errors: [], error_count: 0 };
  const items = [{ id:'A', text:'官网热线' }, { id:'B', text:'分店热线' }];
  const missing = { key:'q1', items, missing:{purpose:'用它来做什么？'} };
  const follow = { key:'q2', items:items.slice(0,1), conditions:{approval:'已获批吗？'}, clause:'批准后公开' };
  request.mockResolvedValueOnce({ ...base, questions:[missing] })
    .mockResolvedValueOnce({ ...base, questions:[missing,follow] })
    .mockResolvedValueOnce({batch_id:'b'});
  await importer.open(new File(['资料'], '热线.csv'), true);
  await wrapper.findAll('.agent-questions input[type=checkbox]')[1].setValue(true);
  expect(wrapper.findAll('.answer-row')).toHaveLength(2);
  await wrapper.find('.answer-row input').setValue('对外联系');
  await importer.confirm();
  expect(request.mock.calls.at(-1)[0]).toBe('/api/batches/preview');
  expect(wrapper.text()).toContain('批准后公开');
  expect(wrapper.find('.answer-row select').element.value).toBe('');
  await wrapper.find('.answer-row select').setValue('yes');
  await importer.confirm();
  const [path, options] = request.mock.calls.at(-1);
  expect(path).toBe('/api/batches/import');
  expect(JSON.parse(options.body.get('answers'))).toEqual({
    q1:{purpose:'对外联系', separate:{1:{}}}, q2:{approval:'yes'},
  });
  wrapper.unmount();
});
it('修改原先补齐的用途会撤销相关的制度回答', async () => {
  const { wrapper, importer } = await setup();
  const items = [{id:'P1',text:'热线'}];
  const base = { ...importer.session.value.preview, can_import:true, errors:[], error_count:0 };
  const missing = {key:'base',items,missing:{purpose:'用途？'}};
  const follow = {key:'extra',items,conditions:{approval:'获批了吗？'}};
  request.mockResolvedValueOnce({...base,questions:[missing]})
    .mockResolvedValueOnce({...base,questions:[{...missing,complete:true},follow]});
  await importer.open(new File(['资料'], '热线.csv'),true);
  await wrapper.find('.answer-row input').setValue('官网联系');
  await importer.confirm();
  await wrapper.find('.answer-row select').setValue('yes');
  await wrapper.find('.agent-questions button').trigger('click');
  await wrapper.find('.answer-row input').setValue('内部使用');
  expect(wrapper.find('.answer-row select').exists()).toBe(false);
  expect(importer.session.value.answers).toEqual({base:{purpose:'内部使用'}});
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

it('分表补空白和修改第 15 行描述后，必须重新核对，导入参数与预览一致', async () => {
  const { wrapper, importer } = await setup();
  const preview = { ...importer.session.value.preview, can_import: true, errors: [], error_count: 0,
    mapping: { table_name: 0, column_name: 1 },
    inventory: { groups: ['table:a','table:b'].map(key => ({ key, label:key.slice(6), count:1,
      blank:{ owner:1,purpose:1,sharing:1 } })),
      entries: [{ row:15, group:'table:b', field:'x17', origin:'unknown', description:'', external_id:'b.x17'}] } };
  request.mockResolvedValue(preview);
  await importer.open(new File(['test'], '字段.xlsx'));
  await wrapper.get('#inventoryOwner').setValue('客服部');
  await wrapper.get('#inventoryTable').setValue('table:b');
  expect(wrapper.get('#inventoryOwner').element.value).toBe('');
  await wrapper.get('#inventoryOwner').setValue('运营部');
  await wrapper.get('[data-field-row="15"]').setValue('积分余额');
  expect(importer.canConfirm.value).toBe(false);
  await importer.check();
  const checked = request.mock.lastCall[1].body;
  expect(JSON.parse(checked.get('table_defaults'))).toEqual({'table:a':{owner:'客服部'},'table:b':{owner:'运营部'}});
  expect(JSON.parse(checked.get('descriptions'))).toEqual({'15':'积分余额'});
  request.mockResolvedValue({ batch_id:'test' });
  await importer.confirm();
  expect(request.mock.lastCall[1].body.get('table_defaults')).toEqual(checked.get('table_defaults'));
  expect(request.mock.lastCall[1].body.get('descriptions')).toEqual(checked.get('descriptions'));
  wrapper.unmount();
});
