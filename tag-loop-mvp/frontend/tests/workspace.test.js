import { beforeEach, expect, it, vi } from 'vitest';
import { createWorkspace } from '../src/stores/workspace.js';
import { request, waitForTask } from '../src/api/client.js';
vi.mock('../src/api/client.js', () => ({ request: vi.fn(), post: vi.fn(), waitForTask: vi.fn() }));
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); });
it('同一知识库的并发加载合并成一组请求，刷新后每库只加载一次', async () => {
  request.mockResolvedValue({ documents: [], rules: [] }); const ws = createWorkspace();
  await Promise.all([ws.loadDocuments('CRM'), ws.loadDocuments('CRM')]); await ws.loadDocuments('CRM');
  expect(request).toHaveBeenCalledTimes(2);
});
it('旧库迟到响应只写入旧库缓存', async () => {
  let resolve; const pending = new Promise(done => { resolve = done; });
  request.mockImplementation(path => path.includes('CRM') ? pending : Promise.resolve({ documents: [{ title: 'HR制度' }], rules: [] }));
  const ws = createWorkspace(); const running = ws.selectKb('CRM'); await ws.selectKb('HR');
  resolve({ documents: [{ title: 'CRM制度' }], rules: [] }); await running;
  expect(ws.state.kb).toBe('HR'); expect(ws.state.documents.HR[0].title).toBe('HR制度');
});
it('保存制度后的刷新绕过旧请求，旧响应不能覆盖新规则', async () => {
  let resolve;
  request.mockReturnValueOnce(new Promise(done => { resolve = done; }))
    .mockResolvedValueOnce({version:'v1'}).mockResolvedValueOnce({documents:['新制度']})
    .mockResolvedValueOnce({version:'v2'});
  const ws = createWorkspace();
  const old = ws.loadDocuments('CRM');
  const fresh = ws.loadDocuments('CRM', true);
  resolve({documents:['旧制度']});
  await Promise.all([old, fresh]);
  expect(ws.state.documents.CRM).toEqual(['新制度']);
  expect(ws.state.rules.CRM.version).toBe('v2');
});
it('刚导入的批次不会被导入前的列表覆盖', async () => {
  let resolve;
  const ws = createWorkspace();
  request.mockReturnValueOnce(new Promise(done => { resolve = done; }))
    .mockResolvedValueOnce({batches:[{batch_id:'new', knowledge_base:ws.state.kb}]})
    .mockResolvedValue({});
  const old = ws.loadBatches();
  const opening = ws.openBatch({batch_id:'new'});
  resolve({batches:[]});
  await Promise.all([old, opening]);
  expect(ws.state.batchId).toBe('new');
  expect(ws.batch.value.batch_id).toBe('new');
});
it('保存审核返回的最新计数不能被旧状态覆盖', async () => {
  const ws = createWorkspace();
  let resolve;
  request.mockReturnValueOnce(new Promise(done => { resolve = done; }));
  const old = ws.refresh();
  ws.applyState({stats: {reviewed: 5}});
  resolve({stats: {reviewed: 4}});
  await old;
  expect(ws.state.data.stats.reviewed).toBe(5);
});
it('同批审核任务全部结束后只刷新一轮，部分失败也更新已保存的数量', async () => {
  const ws = createWorkspace();
  waitForTask.mockResolvedValue({}).mockRejectedValueOnce(new Error('同步失败'));
  request.mockResolvedValue({batches:[]});
  await ws.trackTask([{ id:'a' }, { id:'b' }, { id:'c' }]);
  expect(waitForTask).toHaveBeenCalledTimes(3);
  expect(request.mock.calls.map(([url]) => url)).toEqual(['/api/state', '/api/batches']);
  expect(ws.state.messages[0].message).toContain('同步失败');
});
it('页面状态请求并发去重', async () => {
  request.mockResolvedValue({ stats: {} }); const ws = createWorkspace();
  await Promise.all([ws.refresh(), ws.refresh()]); expect(request).toHaveBeenCalledTimes(1);
});
