/* End-to-end acceptance of the Vue UI against an isolated loopback pilot. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { createRequire } = require('node:module');
let chromium;
try { ({ chromium } = require('playwright')); }
catch { ({ chromium } = createRequire(path.join(os.homedir(), 'AppData/Roaming/npm/node_modules/@playwright/cli/package.json'))('playwright')); }

async function main() {
  const args = Object.fromEntries(process.argv.slice(2).reduce((items, value, index, all) => {
    if (index % 2 === 0) items.push([value.replace(/^--/, ''), all[index + 1]]); return items;
  }, []));
  const url = new URL(args.url);
  assert.equal(url.hostname, '127.0.0.1');
  const output = path.resolve(args.output);
  await fs.mkdir(output, { recursive: false });
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1024 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let documentRequests = [];
  page.on('request', request => { if (request.method() === 'GET' && request.url().includes('/api/knowledge/documents?')) documentRequests.push(request.url()); });
  const fixture = path.join(__dirname, '../examples/retail-crm-demo');
  const kb = 'Vue流程验收-' + Date.now();
  const reviewer = 'Vue验收审核员';
  const report = { knowledge_base: kb, periods: [], checks: [] };
  const api = async endpoint => {
    const response = await context.request.get(url.origin + endpoint);
    assert.ok(response.ok(), endpoint + ': ' + await response.text()); return response.json();
  };
  const responseTo = (endpoint, action) => Promise.all([
    page.waitForResponse(response => response.request().method() === 'POST' && response.url().includes(endpoint)), action(),
  ]).then(async ([response]) => { assert.ok(response.ok(), await response.text()); return response.json(); });
  async function poll(load, ready) {
    const deadline = Date.now() + 120000;
    while (Date.now() < deadline) {
      const value = await load();
      if (ready(value)) return value;
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    throw new Error('后台任务未在120秒内完成');
  }
  async function waitBatch(id) {
    await poll(() => api('/api/batches'), data => {
      const batch = data.batches.find(item => item.batch_id === id);
      return batch && batch.suggested + batch.failed === batch.total;
    });
  }
  async function selectRecord(id) {
    await page.locator(`[data-record-id="${id}"]`).click();
    await page.locator('#reviewDetail h2').waitFor();
    await page.waitForFunction(id => document.querySelector(`[data-record-id="${id}"]`)?.closest('.queue-item')?.classList.contains('is-selected'), id);
  }
  try {
    await page.goto(url.origin);
    await page.getByRole('button', { name: '新建知识库', exact: true }).waitFor();
    assert.equal(documentRequests.length, 1, '首次打开只读取一次当前知识库制度');
    await page.getByRole('button', { name: '新建知识库', exact: true }).click();
    await page.getByLabel('新知识库名称').fill(kb);
    await page.getByRole('button', { name: '继续添加制度', exact: true }).click();
    await page.getByLabel('制度标题', { exact: true }).fill('澄禾零售 CRM 数据分类分级制度');
    await page.getByLabel('制度版本', { exact: true }).fill('v1');
    await page.getByLabel('制度正文', { exact: true }).fill(await fs.readFile(path.join(fixture, '01-分级制度.txt'), 'utf8'));
    await responseTo('/api/knowledge/documents', () => page.getByRole('button', { name: '保存制度', exact: true }).click());
    await page.getByText('使用已有 CSV 规则表', { exact: true }).click();
    await page.getByLabel('规则版本', { exact: true }).fill('CRM-vue-v1');
    await responseTo('/api/governance/rules', () => page.getByLabel('启用规则表', { exact: true }).setInputFiles(path.join(fixture, '02-企业规则.csv')));
    await page.getByRole('button', { name: '制度已准备，继续上传', exact: true }).click();
    report.checks.push('从页面新建知识库、保存制度、上传规则');
    for (const [period, filename, expectedTotal, inherited] of [
      [1, '03-第一期资产清单.csv', 4, 0], [2, '04-第二期资产清单.csv', 5, 3],
    ]) {
      await page.locator('a.brand').click();
      await page.getByRole('button', { name: '上传 Excel / CSV', exact: true }).waitFor();
      await page.locator('input[accept=".xlsx,.csv"]').setInputFiles(path.join(fixture, filename));
      await page.locator('#tableImportDialog').waitFor({ state: 'visible' });
      await page.waitForFunction(() => document.querySelector('#tableImportConfirm') && !document.querySelector('#tableImportConfirm').disabled);
      const imported = await responseTo('/api/batches/import', () => page.locator('#tableImportConfirm').click());
      assert.equal(imported.total, expectedTotal);
      await waitBatch(imported.batch_id);
      let rows = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'all', page_size: 100 }))).items;
      assert.equal(rows.filter(item => item.reviewed).length, inherited);
      await page.getByRole('button', { name: '常规项批量确认', exact: true }).click();
      const bulk = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'bulk', page_size: 100 }))).items;
      if (bulk.length) {
        await page.getByLabel('勾选本页常规项').check();
        await page.locator('#bulkReviewer').fill(reviewer);
        const saved = await responseTo('/bulk-review', () => page.getByRole('button', { name: '确认所选常规项', exact: true }).click());
        assert.equal(saved.accepted.length, bulk.length); assert.equal(saved.skipped.length, 0);
      }
      await page.getByRole('button', { name: '逐条核对', exact: true }).click();
      const individual = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'individual', page_size: 100 }))).items;
      if (period === 1 && individual.length > 1) {
        await selectRecord(individual[0].id); await page.locator('#reviewNote').fill('A的独立草稿');
        await selectRecord(individual[1].id); await page.locator('#reviewNote').fill('B的独立草稿');
        await selectRecord(individual[0].id); assert.equal(await page.locator('#reviewNote').inputValue(), 'A的独立草稿');
        report.checks.push('切换审核记录保留各自草稿');
      }
      for (const row of individual) {
        await selectRecord(row.id);
        await page.locator('[data-select-label="L3 敏感"]').click();
        await page.locator('#finalAssetCategory').fill('电子邮箱');
        await page.locator('#reviewerInput').fill(reviewer);
        await page.locator('#reviewNote').fill('已核对为客户个人电子邮箱，按制度第三条确认。');
        await responseTo(`/api/records/${row.id}/review`, () => page.locator('#saveReviewButton').click());
      }
      await page.locator('#workflowPublisher').fill(reviewer);
      await responseTo('/publish', () => page.getByRole('button', { name: '保存本期结果', exact: true }).click());
      await page.getByRole('button', { name: '已确认', exact: true }).click();
      rows = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'all', page_size: 100 }))).items;
      for (const row of rows.filter(item => item.governance.protection_status !== 'applied')) {
        await selectRecord(row.id);
        await page.getByLabel('谁做的', { exact: true }).fill(reviewer);
        await page.getByLabel('做了什么（可填工单号）', { exact: true }).fill('验收模拟检查，已核对原系统授权。');
        await responseTo('/protection/', () => page.getByRole('button', { name: '保存检查记录', exact: true }).click());
      }
      const downloadPromise = page.waitForEvent('download');
      await page.getByRole('link', { name: '导出最终结果', exact: true }).click();
      await (await downloadPromise).saveAs(path.join(output, `CRM-period-${period}.csv`));
      const finished = (await api('/api/batches')).batches.find(item => item.batch_id === imported.batch_id);
      assert.equal(finished.reviewed, expectedTotal); assert.equal(finished.protection_done, expectedTotal); assert.ok(finished.published_at);
      const finalRows = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'all', page_size: 100 }))).items;
      for (const row of finalRows) assert.ok(row.reviewed && row.human_label && row.reviewer);
      report.periods.push({ records: expectedTotal, inherited, bulk: bulk.length, individual: individual.length, batch_id: imported.batch_id });
      await page.screenshot({ path: path.join(output, `period-${period}.png`), fullPage: true });
      if (period === 1 && args['train-bge'] === 'true') {
        await page.getByRole('button', { name: '模型训练', exact: true }).click();
        const submitted = await responseTo('/api/tasks/train-adapter', () =>
          page.getByRole('button', { name: '训练本库 BGE 模型', exact: true }).click());
        const completed = (await poll(() => api('/api/tasks/' + submitted.task.id), data =>
          ['completed', 'failed'].includes(data.task.status))).task;
        assert.equal(completed.status, 'completed', completed.error);
        assert.equal(completed.result.model.base_model, 'BAAI/bge-base-zh-v1.5');
        report.checks.push('页面训练本库BGE模型，第二期继续使用训练结果');
      }
    }
    await page.locator('a.brand').click();
    const batchesBeforePreview = (await api('/api/batches')).batches.filter(item => item.knowledge_base === kb).length;
    await page.locator('input[accept=".xlsx,.csv"]').setInputFiles(path.join(fixture, '07-企业原表导入示例.xlsx'));
    await page.waitForFunction(() => document.querySelector('#tableImportConfirm') && !document.querySelector('#tableImportConfirm').disabled);
    assert.equal(await page.locator('#tableImportHeaderRow').inputValue(), '3');
    assert.equal(await page.locator('#tableImportSheet').inputValue(), 'CRM资产清单');
    assert.ok((await page.locator('#tableImportPreview').innerText()).includes('CRM-001'));
    await page.locator('#tableImportCancel').click();
    assert.equal((await api('/api/batches')).batches.filter(item => item.knowledge_base === kb).length, batchesBeforePreview);
    report.checks.push('Excel多工作表、第三行表头识别、取消预览不创建批次');
    await page.locator('.single-trial summary').click();
    await page.getByLabel('数据名称', { exact: true }).fill('Vue单条分析');
    await page.getByLabel('需要分级的内容', { exact: true }).fill('客户联系电话13800138000，仅限客服回访。');
    const analysis = await responseTo('/api/documents/analyze', () => page.getByRole('button', { name: '生成本次分级建议', exact: true }).click());
    assert.ok(analysis.result.prediction.entities.some(item => item.label === '手机号'));
    await page.getByRole('button', { name: '继续核对这条数据' }).click();
    await page.locator('#reviewDetail h2').waitFor();
    assert.equal(await page.locator('#reviewDetail h2').innerText(), 'Vue单条分析');
    await page.locator('a.brand').click();
    documentRequests = [];
    await page.reload();
    await page.getByRole('button', { name: '上传 Excel / CSV', exact: true }).waitFor();
    assert.equal(documentRequests.length, 1, '刷新页面只读取一次当前知识库制度');
    await page.locator('#workflowKnowledgeBase').selectOption('默认知识库');
    await page.locator('#workflowKnowledgeBase').selectOption(kb);
    assert.equal(await page.locator('#workflowKnowledgeBase').inputValue(), kb);
    await page.getByRole('button', { name: '上传 Excel / CSV', exact: true }).waitFor();
    report.checks.push('首次打开和刷新制度请求去重、快速切库后仍显示所选库');
    const lastBatch = report.periods.at(-1).batch_id;
    await page.goto(url.origin + '/?view=review&batch=' + lastBatch);
    await page.locator('#reviewBatchFilter').waitFor({ state: 'attached' });
    assert.equal(await page.locator('#reviewBatchFilter').inputValue(), lastBatch);
    report.checks.push('旧版审核批次链接仍可打开');
    report.checks.push('单条分析与规则检测', '两期表格预览、导入、审核、发布、保护登记与下载');
    await poll(() => api('/api/tasks'), data => data.tasks.every(task => task.status === 'completed'));
    report.checks.push('审核后台任务全部完成');
    assert.deepEqual(errors, []); report.page_errors = errors;
    await fs.writeFile(path.join(output, 'acceptance.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true }).catch(() => {});
    await fs.writeFile(path.join(output, 'failure.txt'), error.stack + '\n' + await page.locator('body').innerText());
    throw error;
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
