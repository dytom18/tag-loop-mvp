import { beforeEach, describe, expect, it, vi } from 'vitest';
import { request } from '../src/api/client.js';
import { useTableImport } from '../src/composables/useTableImport.js';
vi.mock('../src/api/client.js', () => ({ request: vi.fn() }));
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
const file = name => new File(['编号,描述\n0001,数据'], name);
const preview = (name, extra = {}) => ({ file_name: name, sheet: null, sheets: [], header_row: 1,
  mapping: { external_id: 0, text: 1 }, fields: [], columns: [], can_import: true, errors: [], warnings: [], rows: [], ...extra });
function setup() {
  let kb = 'CRM'; const imported = vi.fn(), notify = vi.fn();
  const importer = useTableImport(() => kb, imported, notify);
  return { importer, imported, notify, selectKb(value) { kb = value; importer.cancel(); } };
}
beforeEach(() => vi.clearAllMocks());
describe('上传预览状态', () => {
  it('取消后迟到的响应不恢复预览', async () => {
    const pending = deferred(); request.mockReturnValue(pending.promise);
    const { importer } = setup(); const running = importer.open(file('旧表.csv'));
    importer.cancel(); pending.resolve(preview('旧表.csv')); await running;
    expect(importer.session.value).toBeNull(); expect(importer.canConfirm.value).toBe(false);
  });
  it('重选文件时迟到响应不覆盖新表', async () => {
    const pending = deferred(); request.mockReturnValueOnce(pending.promise).mockResolvedValueOnce(preview('新表.csv'));
    const { importer } = setup(); const running = importer.open(file('旧表.csv'));
    await importer.open(file('新表.csv')); pending.resolve(preview('旧表.csv', { can_import: false })); await running;
    expect(importer.session.value.preview.file_name).toBe('新表.csv'); expect(importer.canConfirm.value).toBe(true);
  });
  it('切换知识库后只提交新库的新文件', async () => {
    const pending = deferred(); request.mockReturnValueOnce(pending.promise).mockResolvedValueOnce(preview('HR.csv'))
      .mockResolvedValueOnce({ batch_id: 'new' });
    const { importer, selectKb, imported } = setup(); const running = importer.open(file('CRM.csv'));
    selectKb('HR'); await importer.open(file('HR.csv')); pending.resolve(preview('CRM.csv')); await running;
    await importer.confirm(); expect(request.mock.calls.at(-1)[1].body.get('knowledge_base')).toBe('HR');
    expect(imported).toHaveBeenCalledWith({ batch_id: 'new' });
  });
  it('共用值修改后必须重新检查', async () => {
    request.mockResolvedValue(preview('表.csv'));
    const { importer } = setup(); await importer.open(file('表.csv'));
    importer.session.value.defaults.owner = '数据治理组'; importer.invalidate();
    await importer.confirm(); expect(request).toHaveBeenCalledTimes(1);
    await importer.check(); expect(importer.canConfirm.value).toBe(true);
    expect(JSON.parse(request.mock.calls.at(-1)[1].body.get('defaults')).owner).toBe('数据治理组');
  });
  it('旧配置的迟到检查不覆盖新配置', async () => {
    request.mockResolvedValueOnce(preview('表.csv'));
    const { importer } = setup(); await importer.open(file('表.csv'));
    const pending = deferred(); request.mockReturnValueOnce(pending.promise).mockResolvedValueOnce(preview('新设置'));
    importer.invalidate(); const running = importer.check(); importer.invalidate(); await importer.check();
    pending.resolve(preview('旧设置', { can_import: false })); await running;
    expect(importer.session.value.preview.file_name).toBe('新设置');
  });
  it('预览外的错误也阻止确认', async () => {
    request.mockResolvedValue(preview('表.csv', { can_import: false, errors: [{ row: 72, message: '编号缺失' }] }));
    const { importer, imported } = setup(); await importer.open(file('表.csv')); await importer.confirm();
    expect(imported).not.toHaveBeenCalled(); expect(request).toHaveBeenCalledTimes(1);
    expect(importer.session.value.preview.errors[0].row).toBe(72);
  });
  it('确认被后端拒绝时保留错误行号并禁止重提', async () => {
    request.mockResolvedValueOnce(preview('表.csv')).mockRejectedValueOnce(Object.assign(new Error('请修正'), {
      payload: { preview: preview('表.csv', { can_import: false, errors: [{ row: 3, message: '编号重复' }] }) },
    }));
    const { importer } = setup(); await importer.open(file('表.csv')); await importer.confirm();
    expect(importer.session.value.preview.errors[0].row).toBe(3); expect(importer.canConfirm.value).toBe(false);
  });
  it('工作表超限时仍保留其他工作表选择', async () => {
    request.mockRejectedValueOnce(Object.assign(new Error('超过2000条'), { payload: {
      preview: preview('表.xlsx', { sheets: ['超限', '本期'], sheet: '超限', can_import: false }),
    } })).mockResolvedValueOnce(preview('表.xlsx', { sheets: ['超限', '本期'], sheet: '本期' }));
    const { importer } = setup(); await importer.open(file('表.xlsx'));
    expect(importer.session.value.preview.sheets).toContain('本期');
    importer.session.value.sheet = '本期'; importer.invalidate(); await importer.check();
    expect(importer.canConfirm.value).toBe(true);
  });
  it('重复点击确认只提交一次且提交中不能取消', async () => {
    request.mockResolvedValueOnce(preview('表.csv')); const pending = deferred();
    const { importer } = setup(); await importer.open(file('表.csv')); request.mockReturnValueOnce(pending.promise);
    const running = importer.confirm(); importer.cancel(); await importer.confirm();
    expect(importer.session.value.submitting).toBe(true); expect(request).toHaveBeenCalledTimes(2);
    pending.resolve({ batch_id: 'saved' }); await running; expect(importer.session.value).toBeNull();
  });
});
