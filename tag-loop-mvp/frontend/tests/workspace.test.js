import { beforeEach, expect, it, vi } from 'vitest';
import { createWorkspace } from '../src/stores/workspace.js';
import { request } from '../src/api/client.js';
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
it('页面状态请求并发去重', async () => {
  request.mockResolvedValue({ stats: {} }); const ws = createWorkspace();
  await Promise.all([ws.refresh(), ws.refresh()]); expect(request).toHaveBeenCalledTimes(1);
});
