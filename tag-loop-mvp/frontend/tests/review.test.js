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
    trackTask: vi.fn(), loadBatches: vi.fn().mockResolvedValue([]) };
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
it('后台刷新同一队列时保留令牌仍有效的勾选', async () => {
  const { review, workspace } = setup(); workspace.state.batchId = 'batch'; review.filter.status = 'bulk';
  request.mockResolvedValue({ items: [{ ...a, bulk_review_token: 'valid' }], total: 1, pages: 1 });
  await review.loadQueue(); review.toggle(1, true); await review.loadQueue();
  expect(review.selected.value.has(1)).toBe(true);
  request.mockResolvedValue({ items: [{ ...a, bulk_review_token: 'changed' }], total: 1, pages: 1 });
  await review.loadQueue(); expect(review.selected.value.has(1)).toBe(false);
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
