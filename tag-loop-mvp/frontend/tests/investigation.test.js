import { mount, flushPromises } from '@vue/test-utils';
import { reactive, ref } from 'vue';
import { expect, it, vi } from 'vitest';
import { request } from '../src/api/client.js';
import { workspaceKey } from '../src/stores/workspace.js';
import InvestigationPanel from '../src/components/InvestigationPanel.vue';
vi.mock('../src/api/client.js', () => ({ request: vi.fn() }));

function setup(record) {
  const ws = { state: reactive({ kb: 'CRM' }), knowledgeBases: ref(['CRM', '人事']) };
  return mount(InvestigationPanel, { props: { record }, global: { provide: { [workspaceKey]: ws } } });
}
it('显示后端实际采用的查证流程', async () => {
  const panel = setup();
  await panel.get('textarea').setValue('客户邮箱');
  for (const workflow of ['langgraph', 'python']) {
    request.mockResolvedValueOnce({ result: { status: 'manual', workflow, steps: [] } });
    await panel.get('[data-investigate]').trigger('click');
    await flushPromises();
    expect(panel.text()).toContain(workflow === 'langgraph' ? 'LangGraph 安排查证步骤' : '本地程序安排查证步骤');
  }
  panel.unmount();
});
it('切换记录后丢弃上条记录迟到的结果', async () => {
  let finish;
  request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
  const panel = setup({ id: 1, knowledge_base: 'CRM' });
  await panel.get('[data-investigate]').trigger('click');
  expect(JSON.parse(request.mock.lastCall[1].body)).toEqual({ knowledge_base: 'CRM', record_id: 1 });
  await panel.setProps({ record: { id: 2, knowledge_base: 'CRM' } });
  finish({ result: { suggestion: '旧结果' } });
  await flushPromises();
  expect(panel.text()).not.toContain('旧结果');
  expect(panel.get('[data-investigate]').element.disabled).toBe(false);
});
it('只补缺失信息，试算不会调用审核保存', async () => {
  const panel = setup({ id: 3, knowledge_base: 'CRM' });
  request.mockResolvedValue({ result: { status: 'needs_info', questions: { purpose: '用来做什么？' }, steps: [] } });
  await panel.get('[data-investigate]').trigger('click');
  await flushPromises();
  await panel.get('input').setValue('回访');
  await panel.get('[data-investigate]').trigger('click');
  expect(request.mock.lastCall[0]).toBe('/api/experiments/investigate');
  expect(JSON.parse(request.mock.lastCall[1].body).facts).toEqual({ purpose: '回访' });
});
it('原句建议必须由用户确认，换描述后清掉带入的信息', async () => {
  const panel = setup();
  request.mockResolvedValue({ result: { status: 'needs_info', questions: { purpose: '用途' }, steps: [],
    hints: { purpose: { value: '回访', quote: '用于回访' } } } });
  await panel.get('textarea').setValue('客户邮箱，用于回访');
  await panel.get('[data-investigate]').trigger('click');
  await flushPromises();
  expect(panel.get('[name=purpose]').element.value).toBe('');
  expect(panel.text()).toContain('用于回访');
  await panel.get('[data-apply-hints]').trigger('click');
  expect(panel.get('[name=purpose]').element.value).toBe('回访');
  await panel.get('textarea').setValue('工资表');
  expect(panel.get('[name=purpose]').element.value).toBe('');
});
it('只带入用户保留的项目，且不自动发起下一次请求', async () => {
  request.mockClear();
  const panel = setup({ id: 7, knowledge_base: 'CRM' });
  request.mockResolvedValue({ result: { status: 'needs_info', questions: { purpose:'用途', sharing:'范围' },
    hints: { purpose: { value:'回访', quote:'用于回访' }, sharing: { value:'内部', quote:'仅限内部' } } } });
  await panel.get('[data-investigate]').trigger('click');
  await flushPromises();
  await panel.findAll('input[type=checkbox]')[1].setValue(false);
  await panel.get('[data-apply-hints]').trigger('click');
  expect(request).toHaveBeenCalledTimes(1);
  expect(panel.get('[name=sharing]').element.value).toBe('');
  await panel.get('[data-investigate]').trigger('click');
  expect(JSON.parse(request.mock.lastCall[1].body).facts).toEqual({ purpose:'回访' });
});
