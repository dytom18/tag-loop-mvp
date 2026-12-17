import { mount, flushPromises } from '@vue/test-utils';
import { reactive, computed, ref } from 'vue';
import { beforeEach, it, expect, vi } from 'vitest';
import BatchAgent from '../src/components/BatchAgent.vue';
import { useTableImport } from '../src/composables/useTableImport.js';
import { workspaceKey } from '../src/stores/workspace.js';
import { post, request } from '../src/api/client.js';

vi.mock('../src/api/client.js', () => ({ post: vi.fn(), request: vi.fn() }));
beforeEach(() => vi.resetAllMocks());
const preview = { can_import: true, sheets: ['清单'], sheet: '清单', mapping: {}, header_row: 1 };
it('助手只自动提交检查通过的单表，保留盘点期和知识库', async () => {
  request.mockResolvedValueOnce(preview).mockResolvedValueOnce({ batch_id: 'b' });
  const ready = vi.fn();
  const imp = useTableImport(() => 'CRM', ready, vi.fn());
  await imp.open(new File(['a'], 'a.xlsx'), true);
  expect(ready).toHaveBeenCalledWith({ batch_id: 'b' });
  const data = request.mock.calls[1][1].body;
  expect(data.get('knowledge_base')).toBe('CRM');
  expect(data.get('agent')).toBe('1');
  expect(JSON.parse(data.get('defaults')).inventory_round).toBeTruthy();
});
it('首次预览迟到不能替用户提交后来手动重查的表格', async () => {
  let resolve;
  request.mockReturnValueOnce(new Promise(done => { resolve = done; })).mockResolvedValue(preview);
  const ready = vi.fn();
  const imp = useTableImport(() => 'CRM', ready, vi.fn());
  const opening = imp.open(new File(['x'], 'x.xlsx'), true);
  imp.invalidate();
  await imp.check();
  resolve(preview);
  await opening;
  expect(ready).not.toHaveBeenCalled();
  expect(imp.canConfirm.value).toBe(true);
});
it('需要补信息或多个工作表时先询问，切库后不提交', async () => {
  let kb = 'CRM';
  const imp = useTableImport(() => kb, vi.fn(), vi.fn());
  const file = new File(['x'], 'x.xlsx');
  for (const extra of [{ sheets: ['清单', '说明'] }, { questions: [{key: 'one'}] }]) {
    request.mockResolvedValueOnce({ ...preview, ...extra });
    await imp.open(file, true);
    expect(imp.session.value).toBeTruthy();
  }
  kb = 'HR';
  await imp.confirm();
  expect(request).toHaveBeenCalledTimes(2);
});
it('风险记录不能一键确认，过期的分组结果不能覆盖当前知识库', async () => {
  const state = reactive({ view:'review', batchId:'b', kb:'CRM' });
  const ws = { state, batch: computed(() => ({ total:3, suggested:3, failed:0, reviewed:0 })) };
  let resolve;
  post.mockReturnValueOnce(new Promise(r => { resolve = r; })).mockResolvedValue({ individual:2, regular:1 });
  const wrapper = mount(BatchAgent, { props: {review:{hasEdits:ref(false)}}, global:{provide:{[workspaceKey]:ws}} });
  state.batchId='other'; state.kb='人事';
  await flushPromises();
  resolve({ individual:0, regular:3 });
  await flushPromises();
  expect(wrapper.text()).toContain('先核对这 2 条');
  expect(wrapper.find('form').exists()).toBe(false);
  wrapper.unmount();
});
