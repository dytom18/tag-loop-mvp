export async function request(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (data.code === 'backend_unavailable') window.dispatchEvent(new Event('tagloop:backend-unreachable'));
    const error = new Error(data.error || `请求失败（${response.status}）`);
    error.payload = data;
    throw error;
  }
  return data;
}

export function post(path, body = {}) {
  return request(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
}

export async function waitForTask(initial, signal) {
  if (!initial) return null;
  const deadline = Date.now() + 180000;
  while (Date.now() < deadline) {
    signal?.throwIfAborted();
    const { task } = await request(`/api/tasks/${initial.id}`, { signal });
    if (task.status === 'completed') return task.result;
    if (task.status === 'failed') throw new Error(task.error || '后台任务失败');
    await new Promise(resolve => setTimeout(resolve, 300));
  }
  throw new Error('后台任务仍在运行，请在任务列表查看进度');
}
