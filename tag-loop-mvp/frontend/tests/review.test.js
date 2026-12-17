import { beforeEach, expect, it, vi } from 'vitest';
import { reactive } from 'vue';
import { useReview } from '../src/composables/useReview.js';
import { request, post } from '../src/api/client.js';
vi.mock('../src/api/client.js', () => ({ request: vi.fn(), post: vi.fn() }));
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
const a = { id: 1, text: 'A', machine_label: 'L2 内部', reviewed: false };
const b = { id: 2, text: 'B', machine_label: 'L3 敏感', reviewed: false };
function setup() {
  const workspace = { state: reactive({ kb: 'CRM', batchId: '', view: 'review' }), notify: vi.fn(),
    applyState(data) { this.state.data = data; }, trackTask: vi.fn(), loadBatches: vi.fn().mockResolvedValue([]) };
  request.mockImplementation(async path => path.includes('/similar') ? { cases: [] }
    : { record: path.endsWith('/2') ? { ...b } : { ...a } });
  return { review: useReview(workspace), workspace };
}
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); });
it('A 的迟到详情不能覆盖 B', async () => {
  const { review } = setup(); const pending = deferred(); request.mockReturnValueOnce(pending.promise);
  const running = review.select(1); await review.select(2); pending.resolve({ record: a }); await running;
  expect(review.record.value.id).toBe(2);
});
it('每条记录独立保留级别、理由、审核人和类别草稿', async () => {
  const { review } = setup(); await review.select(1);
  Object.assign(review.draft.value, { label: 'L3 敏感', note: 'A理由', reviewer: '审核甲', category: '邮箱' });
  await review.select(2); review.draft.value.note = 'B理由'; await review.select(1);
  expect(review.draft.value).toMatchObject({ label: 'L3 敏感', note: 'A理由', reviewer: '审核甲', category: '邮箱' });
});
it('A 的迟到保存不会切走 B 或清空 B 草稿', async () => {
  const { review } = setup(); await review.select(1); const pending = deferred(); post.mockReturnValue(pending.promise);
  const running = review.save(); await review.select(2); review.draft.value.note = '正在写B';
  pending.resolve({ result: { label: a.machine_label }, state: {} }); await running;
  expect(review.record.value.id).toBe(2); expect(review.draft.value.note).toBe('正在写B');
});
it('切换知识库后，迟到的单条保存不会覆盖新库页面状态', async () => {
  const { review, workspace } = setup();
  await review.select(1);
  const pending = deferred(); post.mockReturnValueOnce(pending.promise);
  const saving = review.save();
  workspace.state.kb = 'HR'; review.clearSelection();
  const current = { library: 'HR' }; workspace.state.data = current;
  pending.resolve({ result: {}, state: { library: 'CRM' } });
  await saving;
  expect(workspace.state.data).toEqual(current);
  expect(workspace.loadBatches).not.toHaveBeenCalled();
});
it('切换知识库后，迟到的批量保存不会覆盖新库页面状态', async () => {
  const { review, workspace } = setup();
  workspace.state.batchId = 'batch';
  review.queue.value = { items: [{ ...a, bulk_review_token: 'token' }] };
  review.toggle(1, true); review.bulkReviewer.value = '审核员';
  const pending = deferred(); post.mockReturnValueOnce(pending.promise);
  const saving = review.saveBulk();
  workspace.state.kb = 'HR'; workspace.state.batchId = ''; review.clearSelection();
  workspace.state.data = { library: 'HR' };
  pending.resolve({ accepted: [], skipped: [], state: { library: 'CRM' } });
  await saving;
  expect(workspace.state.data).toEqual({ library: 'HR' });
});
it('等待批量确认时新选的记录和草稿不会被迟到响应切走', async () => {
  const { review, workspace } = setup(); workspace.state.batchId = 'batch';
  review.queue.value = { items: [{ ...a, bulk_review_token: 'token' }, b] };
  review.toggle(1, true); review.bulkReviewer.value = '审核员';
  const pending = deferred(); post.mockReturnValueOnce(pending.promise);
  const saving = review.saveBulk();
  request.mockResolvedValueOnce({ record: { ...b, batch_id: 'batch' } });
  await review.select(2); review.draft.value.note = '继续核对B';
  const selectedRecord = review.record.value;
  request.mockResolvedValue({ items: [b], pages: 1, total: 1 });
  pending.resolve({ accepted: [{ task: null }], skipped: [], state: {} }); await saving;
  expect(review.record.value.id).toBe(2);
  expect(review.record.value).toBe(selectedRecord);
  expect(review.draft.value.note).toBe('继续核对B');
  expect(review.queue.value.items).toEqual([b]);
  expect(review.selected.value.size).toBe(0);
});
it('队列刷新移除当前记录时，切到有效记录并保留原草稿', async () => {
  const { review } = setup(); await review.select(1);
  review.draft.value.note = 'A草稿';
  request.mockResolvedValueOnce({ items: [b], page: 1, pages: 1, total: 1 });
  await review.loadQueue();
  expect(review.record.value.id).toBe(2);
  expect(review.drafts[1].note).toBe('A草稿');
});
it('读取详情时清空选择会立即结束加载状态', async () => {
  const { review } = setup(); const pending = deferred(); request.mockReturnValueOnce(pending.promise);
  const selecting = review.select(1);
  expect(review.loading.value).toBe(true);
  await review.select(null);
  expect(review.loading.value).toBe(false);
  pending.resolve({ record: a }); await selecting;
  expect(review.record.value).toBeNull();
});
it('单条审核已保存后，批次刷新失败会准确说明已保存', async () => {
  const { review, workspace } = setup(); await review.select(1);
  post.mockResolvedValue({ result: {}, state: {} });
  workspace.loadBatches.mockRejectedValue(new Error('网络中断'));
  await review.save();
  expect(workspace.notify).toHaveBeenCalledWith(expect.stringMatching(/已保存.*刷新.*网络中断/), true);
});
it('批量审核已保存后，刷新失败仍显示本次确认数量', async () => {
  const { review, workspace } = setup(); workspace.state.batchId = 'batch';
  review.queue.value = { items: [{ ...a, bulk_review_token: 'token' }] };
  review.toggle(1, true); review.bulkReviewer.value = '审核员';
  post.mockResolvedValue({ accepted: [{ task: null }], skipped: [], state: {} });
  workspace.loadBatches.mockRejectedValue(new Error('网络中断'));
  await review.saveBulk();
  expect(workspace.notify).toHaveBeenCalledWith(expect.stringMatching(/已确认 1 条.*刷新.*网络中断/), true);
});
it('保存失败保留草稿并恢复按钮状态', async () => {
  const { review } = setup(); await review.select(1); review.draft.value.note = '保留';
  post.mockRejectedValue(new Error('断线')); await review.save();
  expect(review.draft.value.note).toBe('保留'); expect(review.savingId.value).toBeNull();
});
it('A 的迟到重算不会覆盖 B', async () => {
  const { review } = setup(); await review.select(1); const pending = deferred(); post.mockReturnValue(pending.promise);
  const running = review.reanalyze(); await review.select(2); pending.resolve({}); await running;
  expect(review.record.value.id).toBe(2); expect(review.draft.value.label).toBe(b.machine_label);
});
it('重算保留手工选择和说明', async () => {
  const { review } = setup(); await review.select(1); review.chooseLabel('L4 核心'); review.draft.value.note = '手写';
  post.mockResolvedValue({}); await review.reanalyze();
  expect(review.draft.value.label).toBe('L4 核心'); expect(review.draft.value.note).toBe('手写');
});
it('迟到队列响应不会改动用户刚选中的记录', async () => {
  const { review } = setup(); const pending = deferred(); request.mockReturnValueOnce(pending.promise);
  const running = review.loadQueue({ selectFirst: true }); await review.select(2);
  pending.resolve({ items: [a], total: 1, pages: 1 }); await running; expect(review.record.value.id).toBe(2);
});
it('修改等级必须填写说明，批次审核必须填写审核人', async () => {
  const { review } = setup(); await review.select(1); review.chooseLabel('L4 核心'); await review.save();
  expect(post).not.toHaveBeenCalled();
  review.record.value.batch_id = 'batch'; review.draft.value.note = '理由'; await review.save(); expect(post).not.toHaveBeenCalled();
});
it('只改类别、等级保持不变时可以留空理由', async () => {
  const { review } = setup();
  request.mockResolvedValueOnce({ record: { ...a, batch_id: 'batch', governance: { category: '运营统计' } } });
  post.mockResolvedValue({ result: {}, state: {} });
  await review.select(1);
  Object.assign(review.draft.value, { category: '电子邮箱', reviewer: '审核员' });
  expect(review.noteRequired.value).toBe(false);
  await review.save();
  expect(post).toHaveBeenCalledWith('/api/records/1/review', {
    label: a.machine_label, category: '电子邮箱', reviewer: '审核员', note: '',
  });
});
it('尚无建议级别时，人工首次定级可留空理由', async () => {
  const { review } = setup();
  request.mockResolvedValueOnce({ record: { ...a, machine_label: null } });
  post.mockResolvedValue({ result: {}, state: {} });
  await review.select(1);
  review.chooseLabel('L3 敏感');
  expect(review.noteRequired.value).toBe(false);
  await review.save();
  expect(post).toHaveBeenCalledWith('/api/records/1/review', expect.objectContaining({ label: 'L3 敏感', note: '' }));
});
it('最后一页的记录确认完后，采用服务端调整后的页码', async () => {
  const { review } = setup();
  review.filter.page = 3;
  request.mockResolvedValueOnce({ items: [b], page: 2, pages: 2, total: 32 });
  await review.loadQueue({ selectFirst: true });
  expect(review.filter.page).toBe(2);
  expect(review.queue.value.pages).toBe(2);
  expect(review.selectedId.value).toBe(2);
});
it('后台刷新同一队列时保留令牌仍有效的勾选', async () => {
  const { review, workspace } = setup(); workspace.state.batchId = 'batch'; review.filter.status = 'bulk';
  request.mockResolvedValue({ items: [{ ...a, bulk_review_token: 'valid' }], total: 1, pages: 1 });
  await review.loadQueue(); review.toggle(1, true); await review.loadQueue();
  expect(review.selected.value.has(1)).toBe(true);
  request.mockResolvedValue({ items: [{ ...a, bulk_review_token: 'changed' }], total: 1, pages: 1 });
  await review.loadQueue(); expect(review.selected.value.has(1)).toBe(false);
});
it('带改判草稿的记录不能被批量按机器建议确认', async () => {
  const { review, workspace } = setup();
  workspace.state.batchId = 'batch';
  request.mockResolvedValueOnce({ record: { ...a, batch_id: 'batch' } });
  await review.select(1);
  review.chooseLabel('L3 敏感');
  review.draft.value.note = '备注里有客户邮箱';
  review.queue.value = { items: [{ ...a, bulk_review_token: 'token' }] };
  review.toggle(1, true);
  review.bulkReviewer.value = '审核甲';
  await review.saveBulk();
  expect(post).not.toHaveBeenCalled();
  expect(review.selected.value.size).toBe(0);
  expect(review.drafts[1].note).toBe('备注里有客户邮箱');
});
it('重复保存被合并，批量提交只携带当前页的有效令牌', async () => {
  const { review, workspace } = setup(); workspace.state.batchId = 'batch';
  review.queue.value = { items: [{ ...a, bulk_review_token: 'token' }, b], total: 2, pages: 1 };
  review.toggle(1, true); review.toggle(2, true); review.bulkReviewer.value = '审核甲';
  const pending = deferred(); post.mockReturnValueOnce(pending.promise);
  const running = review.saveBulk(); await review.saveBulk(); expect(post).toHaveBeenCalledTimes(1);
  expect(post.mock.calls[0][1].items).toEqual([{ id: 1, token: 'token' }]);
  request.mockResolvedValue({ items: [], total: 0, pages: 1 }); pending.resolve({ accepted: [], skipped: [], state: {} }); await running;
});


it('单条试算可以直接打开指定记录，即使它没有排在第一页', async () => {
  const { review } = setup();
  request.mockResolvedValueOnce({ items: [a], total: 2, pages: 2, page: 1 });
  await review.loadQueue({ focusId: b.id });
  expect(review.record.value.id).toBe(b.id);
  expect(review.draft.value.label).toBe(b.machine_label);
});
it('切换清单后清空上一批的列表，其他批次的详情不能进入审核区', async () => {
  const { review, workspace } = setup();
  review.queue.value = { items: [a] };
  workspace.state.batchId = 'second';
  review.clearSelection();
  expect(review.queue.value.items).toEqual([]);
  request.mockResolvedValueOnce({ record: { ...a, batch_id: 'first' } });
  await review.select(a.id);
  expect(review.record.value).toBeNull();
  expect(review.draft.value).toBeNull();
});
