import { flushPromises, mount } from '@vue/test-utils';
import { computed, reactive } from 'vue';
import { beforeEach, expect, it, vi } from 'vitest';
import TrainingView from '../src/views/TrainingView.vue';
import KnowledgeView from '../src/views/KnowledgeView.vue';
import { workspaceKey } from '../src/stores/workspace.js';
import { post, request } from '../src/api/client.js';

vi.mock('../src/api/client.js', () => ({ request: vi.fn(), post: vi.fn() }));
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
const exportStatus = (kb = 'CRM') => ({
  classification: { ready: true, portable: true, message: '', base_model: `${kb}文字模型`, sample_count: 12, classes: ['L1 公开', 'L3 敏感'] },
  reason: { ready: false, portable: false, message: '还没有训练好的理由模型' },
});
function workspace(pilot = false) {
  const state = reactive({ kb: 'CRM', data: { pilot_mode: pilot, engines: { bge: { running: true } } },
    rules: { CRM: { version: 'CRM-v1' }, B: { version: 'B-v2' } }, documents: {} });
  const ws = { state, knowledgeBases: computed(() => ['CRM', 'B']), notify: vi.fn(), task: vi.fn().mockResolvedValue({}),
    refresh: vi.fn().mockResolvedValue({}), loadDocuments: vi.fn().mockResolvedValue([]), trackTask: vi.fn(),
    selectKb: vi.fn(async kb => { state.kb = kb; }) };
  return ws;
}
it('切库时制度草稿各自保留，迟到的 TXT 只填回原库', async () => {
  const ws = workspace();
  const wrapper = mount(KnowledgeView, { global: { provide: { [workspaceKey]: ws } } });
  const title = wrapper.get('#documentFormTitle');
  const body = wrapper.get('#documentFormContent');
  await title.setValue('客户制度');
  const read = deferred();
  const input = wrapper.get('input[accept=".txt"]');
  Object.defineProperty(input.element, 'files', { value: [{text: () => read.promise}] });
  await input.trigger('change');
  await ws.selectKb('B');
  await flushPromises();
  expect(title.element.value).toBe('');
  await body.setValue('人事制度');
  read.resolve('只适用于 CRM');
  await flushPromises();
  expect(body.element.value).toBe('人事制度');
  await ws.selectKb('CRM');
  await flushPromises();
  expect(title.element.value).toBe('客户制度');
  expect(body.element.value).toBe('只适用于 CRM');
  wrapper.unmount();
});
it('保存过程中继续填写的制度正文不会被清空', async () => {
  const ws = workspace();
  const wrapper = mount(KnowledgeView, { global: { provide: { [workspaceKey]: ws } } });
  const save = deferred();
  post.mockReturnValueOnce(save.promise);
  const body = wrapper.get('#documentFormContent');
  await wrapper.get('#documentFormTitle').setValue('制度');
  await body.setValue('初版');
  await wrapper.get('form').trigger('submit');
  await body.setValue('补充版');
  save.resolve({});
  await flushPromises();
  expect(body.element.value).toBe('补充版');
  wrapper.unmount();
});
function statuses(path) {
  if (path.startsWith('/api/models/export/status')) return exportStatus(new URLSearchParams(path.split('?')[1]).get('knowledge_base'));
  if (path.startsWith('/api/reason-model/status')) return { training_samples: 4, model: { available: true, ready: false, min_samples: 3 } };
  if (path === '/api/tasks') return { tasks: [] };
  return {};
}
async function setup(pilot = false) {
  const ws = workspace(pilot);
  const wrapper = mount(TrainingView, { global: { provide: { [workspaceKey]: ws } } });
  await flushPromises(); return { ws, wrapper };
}
beforeEach(() => { vi.clearAllMocks(); localStorage.clear(); request.mockImplementation(async path => statuses(path)); });

it('打开训练页只读状态，不会自动训练；已有模型可独立导出', async () => {
  const { ws, wrapper } = await setup();
  expect(wrapper.find('h1').text()).toBe('模型训练');
  expect(ws.task).not.toHaveBeenCalled();
  expect(request.mock.calls.every(([, options]) => !options || !options.method || options.method === 'GET')).toBe(true);
  expect(wrapper.find('#exportClassificationModel').attributes('href')).toContain('kind=classification');
  expect(wrapper.find('#exportClassificationModel').attributes('target')).toBe('_blank');
  expect(wrapper.find('#exportReasonModel').exists()).toBe(false);
  expect(wrapper.text()).toContain('还没有训练好的理由模型');
  wrapper.unmount();
});

it('发现 BGE 服务掉线后可以重连，整个过程不提交训练任务', async () => {
  const ws = workspace();
  const pending = deferred();
  request.mockImplementation(async (path, options) => {
    if (path === '/_local/bge-start') return options?.method === 'POST' ? pending.promise : { available: true, state: 'stopped' };
    if (path === '/api/engine/connect-bge') return { running: true };
    return statuses(path);
  });
  ws.refresh.mockImplementation(async () => { ws.state.data.engines.bge.running = true; });
  const wrapper = mount(TrainingView, { global: { provide: { [workspaceKey]: ws } } });
  try {
    await flushPromises();
    const button = wrapper.get('#startBgeService');
    expect(wrapper.get('#trainClassificationModel').element.disabled).toBe(true);
    await button.trigger('click');
    await button.trigger('click');
    expect(button.element.disabled).toBe(true);
    expect(request.mock.calls.filter(([path, options]) => path === '/_local/bge-start' && options?.method === 'POST')).toHaveLength(1);
    pending.resolve({ state: 'ready' });
    await flushPromises();
    expect(request).toHaveBeenCalledWith('/api/engine/connect-bge', expect.objectContaining({ method: 'POST' }));
    expect(wrapper.find('#startBgeService').exists()).toBe(false);
    expect(wrapper.get('#trainClassificationModel').element.disabled).toBe(false);
    expect(ws.task).not.toHaveBeenCalled();
  } finally {
    wrapper.unmount();
  }
});

it('明确点击才训练对应知识库，重复点击不会重复提交', async () => {
  const { ws, wrapper } = await setup(); const pending = deferred(); ws.task.mockReturnValueOnce(pending.promise);
  await wrapper.find('#trainClassificationModel').trigger('click');
  await wrapper.find('#trainClassificationModel').trigger('click');
  expect(ws.task).toHaveBeenCalledTimes(1);
  expect(ws.task).toHaveBeenCalledWith('/api/tasks/train-adapter', { knowledge_base: 'CRM' });
  expect(wrapper.find('#trainingKnowledgeBase').element.disabled).toBe(true);
  pending.resolve({}); await flushPromises();
  await wrapper.find('#trainReasonModel').trigger('click'); await flushPromises();
  expect(ws.task).toHaveBeenLastCalledWith('/api/tasks/train-reason-model', { knowledge_base: 'CRM' });
  wrapper.unmount();
});

it('快速切换知识库后，迟到的模型状态不能覆盖当前库', async () => {
  const pending = deferred();
  request.mockImplementation(async path => path.includes('/export/status') && path.includes('CRM') ? pending.promise : statuses(path));
  const ws = workspace(); const wrapper = mount(TrainingView, { global: { provide: { [workspaceKey]: ws } } });
  await wrapper.find('#trainingKnowledgeBase').setValue('B'); await flushPromises();
  expect(wrapper.find('#exportClassificationModel').attributes('href')).toContain('knowledge_base=B');
  pending.resolve(exportStatus('CRM')); await flushPromises();
  expect(wrapper.find('#exportClassificationModel').attributes('href')).toContain('knowledge_base=B');
  expect(wrapper.text()).not.toContain('CRM文字模型');
  wrapper.unmount();
});

it('导出必须带有效模型版本和制度版本，且按当前知识库生成链接', async () => {
  const { wrapper } = await setup();
  expect(wrapper.find('#exportClassificationModel').attributes('href')).toContain('rule_version=CRM-v1');
  await wrapper.find('#trainingModelVersion').setValue('错误版本');
  expect(wrapper.find('#exportClassificationModel').exists()).toBe(false);
  await wrapper.find('#trainingModelVersion').setValue('2.1.0');
  await wrapper.find('#trainingRuleVersion').setValue('');
  expect(wrapper.find('#exportClassificationModel').exists()).toBe(false);
  await wrapper.find('#trainingRuleVersion').setValue('制度2026');
  const params = new URLSearchParams(wrapper.find('#exportClassificationModel').attributes('href').split('?')[1]);
  expect(Object.fromEntries(params)).toMatchObject({ knowledge_base: 'CRM', model_version: '2.1.0', rule_version: '制度2026' });
  wrapper.unmount();
});

it('导入历史审核样本只保存数据，不会顺便启动训练', async () => {
  const { ws, wrapper } = await setup();
  const input = wrapper.find('#trainingSampleFile');
  Object.defineProperty(input.element, 'files', { value: [new File(['text,label\n邮箱,L3 敏感'], '历史.csv')] });
  await input.trigger('change'); await flushPromises();
  const upload = request.mock.calls.find(([path]) => path === '/api/import');
  expect(upload[1].method).toBe('POST');
  expect(upload[1].body.get('knowledge_base')).toBe('CRM');
  expect(ws.task).not.toHaveBeenCalled();
  wrapper.unmount();
});

it('试点模式不提供训练或样本导入操作', async () => {
  const { wrapper } = await setup(true);
  expect(wrapper.find('#trainClassificationModel').exists()).toBe(false);
  expect(wrapper.find('#trainReasonModel').exists()).toBe(false);
  expect(wrapper.find('#trainingSampleFile').exists()).toBe(false);
  expect(wrapper.find('a[href="#experiments"]').exists()).toBe(false);
  wrapper.unmount();
});

it('开发模式可从训练页进入独立的企业分类实验', async () => {
  const { ws, wrapper } = await setup();
  ws.navigate = vi.fn();
  await wrapper.get('a[href="#experiments"]').trigger('click');
  expect(ws.navigate).toHaveBeenCalledWith('experiments');
  expect(ws.task).not.toHaveBeenCalled();
  wrapper.unmount();
});

it('已有模型即使没有业务批次，也能选中并导出', async () => {
  const ws = workspace();
  ws.state.data.engines.neural = { domains: [{ domain: 'CRM已训练实验库' }] };
  const wrapper = mount(TrainingView, { global: { provide: { [workspaceKey]: ws } } });
  await flushPromises();
  expect(wrapper.find('#trainingKnowledgeBase').findAll('option').map(item => item.text())).toContain('CRM已训练实验库');
  await wrapper.find('#trainingKnowledgeBase').setValue('CRM已训练实验库'); await flushPromises();
  await wrapper.find('#trainingRuleVersion').setValue('实验制度v1');
  const query = new URLSearchParams(wrapper.find('#exportClassificationModel').attributes('href').split('?')[1]);
  expect(query.get('knowledge_base')).toBe('CRM已训练实验库');
  wrapper.unmount();
});

it('企业制度页没有模型训练入口，嵌入分级流程时只显示制度和规则', async () => {
  const ws = workspace();
  const wrapper = mount(KnowledgeView, { props: { embedded: true }, global: { provide: { [workspaceKey]: ws } } });
  await flushPromises();
  expect(wrapper.text()).not.toContain('训练本库');
  expect(wrapper.text()).not.toContain('训练理由模型');
  expect(wrapper.text()).not.toContain('服务与后台任务');
  expect(wrapper.find('h1').exists()).toBe(false);
  expect(wrapper.find('#documentFormContent').exists()).toBe(true);
  expect(wrapper.find('#generateRuleDraftsButton').exists()).toBe(true);
  wrapper.unmount();
});
