import { flushPromises, mount } from '@vue/test-utils';
import { beforeEach, expect, it, vi } from 'vitest';
import App from '../src/App.vue';
import { request } from '../src/api/client.js';

vi.mock('../src/api/client.js', () => ({ request: vi.fn(), post: vi.fn(), waitForTask: vi.fn() }));

beforeEach(() => {
  request.mockReset();
  localStorage.clear();
  history.replaceState(null, '', '/');
});

it('无法连接时可启动本地后端，只有服务就绪后才返回工作区', async () => {
  let online = false;
  let finish;
  const starting = new Promise(resolve => { finish = resolve; });
  request.mockImplementation(async (path, options) => {
    if (path === '/_local/backend-start') {
      return options?.method === 'POST' ? starting : { available: true, state: 'stopped' };
    }
    if (!online) throw new Error('暂时无法连接后端');
    return { batches: [], documents: [] };
  });
  const wrapper = mount(App, { global: { stubs: { ClassificationView: true, ImportPreviewDialog: true } } });
  try {
    await flushPromises();
    const button = wrapper.get('#startLocalBackend');
    await button.trigger('click');
    await button.trigger('click');
    expect(button.element.disabled).toBe(true);
    expect(wrapper.text()).toContain('正在启动后端');
    expect(request.mock.calls.filter(([path, options]) =>
      path === '/_local/backend-start' && options?.method === 'POST')).toHaveLength(1);
    online = true;
    finish({ state: 'ready' });
    await flushPromises();
    expect(wrapper.find('classification-view-stub').exists()).toBe(true);
    expect(wrapper.find('#startLocalBackend').exists()).toBe(false);
  } finally {
    wrapper.unmount();
  }
});
