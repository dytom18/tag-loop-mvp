import { beforeEach, expect, it, vi } from 'vitest';
import { mount, flushPromises } from '@vue/test-utils';
import { computed, reactive, ref } from 'vue';
import { createWorkspace, workspaceKey } from '../src/stores/workspace.js';
import { request, post, waitForTask } from '../src/api/client.js';
import HomeView from '../src/views/HomeView.vue';
import ClassificationView from '../src/views/ClassificationView.vue';
import ReviewView from '../src/views/ReviewView.vue';
vi.mock('../src/api/client.js', () => ({ request: vi.fn(), post: vi.fn(), waitForTask: vi.fn() }));
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); });
function setup(batch) {
  const ws = { state: reactive({ kb: 'CRM', view: batch ? 'review' : 'home', batchId: batch?.batch_id || '', data: { stats: {} }, batches: batch ? [{ ...batch }] : [], documents: { CRM: [{ title: 'CRM制度' }] }, rules: {} }),
    notify: vi.fn(), loadDocuments: vi.fn().mockResolvedValue([]), loadBatches: vi.fn(), refresh: vi.fn(), navigate: vi.fn(), selectKb: vi.fn() };
  ws.knowledgeBases = computed(() => ['CRM']); ws.batch = computed(() => ws.state.batches.find(b => b.batch_id === ws.state.batchId));
  const review = { filter: reactive({ status: 'pending' }), queue: ref({ items: [], total: 0 }), selected: ref(new Set()), bulkReviewer: ref(''), bulkSaving: ref(false), skipped: ref([]), clearSelection: vi.fn(), loadQueue: vi.fn(), toggle: vi.fn() };
  return { ws, review };
}
const batch = { batch_id: 'first', knowledge_base: 'CRM', total: 4, reviewed: 1, suggested: 4, inventory_round: '一期' };
it('上传和核对共用一条流程，训练入口不混进日常页面', () => {
  const { ws, review } = setup();
  const wrapper = mount(ClassificationView, { props: { importer: {}, review }, global: { provide: { [workspaceKey]: ws }, stubs: { HomeView: true, ReviewView: true } } });
  expect(wrapper.text()).toContain('上传清单'); expect(wrapper.text()).toContain('分类分级与核对'); expect(wrapper.text()).toContain('保存并导出');
  expect(wrapper.text()).not.toContain('训练本库'); expect(wrapper.find('home-view-stub').exists()).toBe(true);
  wrapper.unmount();
});
it('打开批次直接在同一流程核对，完成后显示第三步', async () => {
  const { ws, review } = setup(batch);
  const wrapper = mount(ClassificationView, { props: { importer: {}, review }, global: { provide: { [workspaceKey]: ws }, stubs: { HomeView: true, ReviewView: true } } });
  expect(wrapper.find('review-view-stub').exists()).toBe(true); expect(wrapper.find('[aria-current="step"]').text()).toContain('分类分级');
  ws.state.batches[0].reviewed = 4; await wrapper.vm.$nextTick();
  expect(wrapper.find('[aria-current="step"]').text()).toContain('保存并导出'); wrapper.unmount();
});
it('未全部核对时不提供最终导出，保存后才显示最终下载', async () => {
  const { ws, review } = setup(batch);
  const wrapper = mount(ReviewView, { props: { review }, global: { provide: { [workspaceKey]: ws }, stubs: { ReviewQueue: true, ReviewDetail: true } } });
  expect(wrapper.find('[data-testid="final-export"]').exists()).toBe(false);
  expect(wrapper.text()).toContain('下载当前进度');
  ws.state.batches[0].reviewed = 4; await wrapper.vm.$nextTick();
  expect(wrapper.text()).toContain('保存本期结果'); expect(wrapper.find('[data-testid="final-export"]').exists()).toBe(false);
  ws.state.batches[0].published_at = 'now'; await wrapper.vm.$nextTick();
  expect(wrapper.find('[data-testid="final-export"]').attributes('href')).toBe('/api/batches/first/export.csv'); wrapper.unmount();
});
it('没有盘点期的旧批次全部确认后可以直接导出结果', async () => {
  const { ws, review } = setup({ ...batch, inventory_round: null });
  const wrapper = mount(ReviewView, { props: { review }, global: { provide: { [workspaceKey]: ws }, stubs: { ReviewQueue: true, ReviewDetail: true } } });
  expect(wrapper.find('[data-testid="final-export"]').exists()).toBe(false);
  ws.state.batches[0].reviewed = 4;
  await wrapper.vm.$nextTick();
  expect(wrapper.find('[data-testid="final-export"]').exists()).toBe(true);
  expect(wrapper.find('[data-testid="final-export"]').attributes('href')).toBe('/api/batches/first/export.csv');
  expect(wrapper.find('#workflowPublisher').exists()).toBe(false);
  expect(wrapper.text()).not.toContain('填写保存人');
  wrapper.unmount();
});
it('继续其他企业的批次时切换到该批次自己的制度库', async () => {
  request.mockImplementation(async path => path === '/api/batches' ? { batches: [{ ...batch, knowledge_base: '另一个企业' }] } : { documents: [], rules: [] });
  waitForTask.mockResolvedValue({});
  const ws = createWorkspace(); await ws.openBatch({ batch_id: 'first' });
  expect(ws.state.kb).toBe('另一个企业'); expect(ws.state.view).toBe('review'); expect(ws.state.batchId).toBe('first');
});
it('从训练返回已有批次时，仍进入能继续核对的状态', () => {
  const ws = createWorkspace(); ws.state.batchId = 'first';
  ws.navigate('training'); ws.navigate('home');
  expect(ws.state.view).toBe('review'); expect(ws.state.batchId).toBe('first');
  ws.navigate('home', ''); expect(ws.state.view).toBe('home');
});
it('重新打开已完成批次时直接展示已确认记录，不留下空队列', async () => {
  const { ws, review } = setup({ ...batch, reviewed: 4, published_at: 'now' });
  const wrapper = mount(ReviewView, { props: { review }, global: { provide: { [workspaceKey]: ws }, stubs: { ReviewQueue: true, ReviewDetail: true } } });
  await flushPromises(); expect(review.filter.status).toBe('reviewed');
  expect(review.loadQueue).toHaveBeenCalledWith({ selectFirst: true }); wrapper.unmount();
});
it('导入后的迟到批次刷新不能把用户切回旧库', async () => {
  let resolve;
  request.mockImplementation(path => path === '/api/batches' ? new Promise(done => { resolve = done; }) : Promise.resolve({ documents: [], rules: [] }));
  const ws = createWorkspace(); await ws.selectKb('CRM');
  const opening = ws.openBatch({ batch_id: 'first' });
  await ws.selectKb('HR');
  resolve({ batches: [batch] }); await opening;
  expect(ws.state.kb).toBe('HR'); expect(ws.state.batchId).toBe('');
});



it('待处理清单包含已核对但还没保存的批次，不混入别的库或已导出的批次', async () => {
  const { ws } = setup();
  ws.state.batches = [
    batch,
    { ...batch, batch_id: 'other', knowledge_base: 'HR', inventory_round: '人事' },
    { ...batch, batch_id: 'second', inventory_round: '二期', reviewed: 4 },
    { ...batch, batch_id: 'third', inventory_round: '三期', reviewed: 4, published_at: 'now' },
  ];
  const wrapper = mount(HomeView, { props: { importer: {} }, global: { provide: { [workspaceKey]: ws } } });
  await wrapper.get('.segments button:last-child').trigger('click');
  const rows = wrapper.findAll('.recent-work li');
  expect(rows).toHaveLength(2);
  expect(rows[0].text()).toContain('继续核对');
  expect(rows[1].text()).toContain('去保存');
  wrapper.unmount();
});
it('拖入一份表格才打开预览，多份不静默丢掉后面的文件', async () => {
  const { ws } = setup();
  const importer = { open: vi.fn() };
  const wrapper = mount(HomeView, { props: { importer }, global: { provide: { [workspaceKey]: ws } } });
  const file = new File(['a'], 'CRM.xlsx');
  await wrapper.get('.dropzone').trigger('drop', { dataTransfer: { files: [file, file] } });
  expect(importer.open).not.toHaveBeenCalled();
  expect(ws.notify).toHaveBeenCalledWith('一次只能上传一份表格。', true);
  await wrapper.get('.dropzone').trigger('drop', { dataTransfer: { files: [file] } });
  expect(importer.open).toHaveBeenCalledWith(file);
  wrapper.unmount();
});
