/* Exercise the continuous CRM workflow. No training requests are permitted. */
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
  assert.ok(args.url && args.output, '用法：node tools/browser_continuous_flow_smoke.js --url http://127.0.0.1:4173 --output 新输出目录');
  const url = new URL(args.url);
  assert.equal(url.hostname, '127.0.0.1', '只允许本机验收');
  const output = path.resolve(args.output);
  await fs.mkdir(output, { recursive: false });
  const browser = await chromium.launch({ channel: 'msedge', headless: args.headed !== 'true' });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1024 }, acceptDownloads: true });
  const page = await context.newPage();
  page.setDefaultTimeout(20000);
  const fixture = path.join(__dirname, '../examples/retail-crm-demo');
  const kb = 'CRM连续流程验收-' + Date.now();
  const reviewer = '连续流程验收员';
  const report = { knowledge_base: kb, url: url.origin, periods: [], checks: [], page_errors: [], training_requests: [], screenshots: [] };
  const isTraining = request => request.method() === 'POST' && /\/api\/(?:tasks\/train[^/?]*|train(?:[/?]|$)|neural\/adapt|experiments\/human-tuning)/.test(request.url());
  // Guard the browser before opening the application. Unexpected training is blocked, not merely logged.
  await context.route('**/api/**', async route => {
    const req = route.request();
    if (isTraining(req)) { await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ error: '验收禁止启动训练' }) }); return; }
    await route.continue();
  });
  page.on('pageerror', error => report.page_errors.push(error.message));
  page.on('request', request => { if (isTraining(request)) report.training_requests.push({ method: request.method(), url: request.url() }); });
  const api = async endpoint => {
    const response = await context.request.get(url.origin + endpoint);
    assert.ok(response.ok(), endpoint + ': ' + await response.text()); return response.json();
  };
  const responseTo = async (endpoint, action) => {
    const [response] = await Promise.all([page.waitForResponse(item => item.request().method() === 'POST' && item.url().includes(endpoint)), action()]);
    assert.ok(response.ok(), endpoint + ': ' + await response.text()); return response.json();
  };
  const daily = () => page.locator('.primary-nav').getByRole('button', { name: /^分类分级/ });
  const records = id => api('/api/records?' + new URLSearchParams({ batch_id: id, status: 'all', page_size: 100, knowledge_base: kb }));
  async function poll(load, ready, description) {
    const deadline = Date.now() + 120000;
    while (Date.now() < deadline) {
      const result = await load(); if (ready(result)) return result;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    throw new Error(description || '后台处理超过120秒');
  }
  async function shot(filename) {
    await page.screenshot({ path: path.join(output, filename), fullPage: true }); report.screenshots.push(filename);
  }
  async function selectRecord(id) {
    await page.locator(`[data-record-id="${id}"]`).click();
    await page.waitForFunction(recordId => document.querySelector(`[data-record-id="${recordId}"]`)?.closest('.queue-item')?.classList.contains('is-selected'), id);
    await page.locator('#reviewDetail h2').waitFor();
  }
  async function assertStage(number) {
    assert.ok((await page.locator('.flow-progress [aria-current="step"]').innerText()).startsWith(String(number)));
  }
  try {
    await page.goto(url.origin);
    await page.getByRole('button', { name: '新建知识库', exact: true }).waitFor();
    await assertStage(1);
    assert.deepEqual(await page.locator('.primary-nav .nav-item').allTextContents(), ['分类分级', '模型训练', '企业制度', '规则设置']);
    assert.equal(await page.getByRole('button', { name: '训练本库 BGE 模型', exact: true }).count(), 0);
    await page.getByRole('button', { name: '新建知识库', exact: true }).click();
    await page.getByLabel('新知识库名称', { exact: true }).fill(kb);
    await page.getByRole('button', { name: '继续添加制度', exact: true }).click();
    const policy = page.locator('.inline-policy'); await policy.waitFor();
    await policy.getByLabel('制度标题', { exact: true }).fill('澄禾零售 CRM 数据分类分级制度');
    await policy.getByLabel('制度版本', { exact: true }).fill('v1');
    await policy.getByLabel('制度正文', { exact: true }).fill(await fs.readFile(path.join(fixture, '01-分级制度.txt'), 'utf8'));
    await responseTo('/api/knowledge/documents', () => policy.getByRole('button', { name: '保存制度', exact: true }).click());
    await policy.getByText('使用已有 CSV 规则表', { exact: true }).click();
    await policy.getByLabel('规则版本', { exact: true }).fill('CRM-continuous-v1');
    await responseTo('/api/governance/rules', () => policy.getByLabel('启用规则表', { exact: true }).setInputFiles(path.join(fixture, '02-企业规则.csv')));
    assert.ok(!page.url().includes('#model'), '制度在日常流程内完成，不跳转管理页面');
    await shot('01-inline-policy.png');
    await page.getByRole('button', { name: '制度已准备，继续上传', exact: true }).click();
    report.checks.push('日常只展示分类分级主流程；同页新建库、保存制度及规则，不跳管理页');

    for (const [period, filename, total, inherited] of [
      [1, '03-第一期资产清单.csv', 4, 0], [2, '04-第二期资产清单.csv', 5, 3],
    ]) {
      await page.getByRole('button', { name: '上传 Excel / CSV', exact: true }).waitFor();
      await page.locator('input[accept=".xlsx,.csv"]').setInputFiles(path.join(fixture, filename));
      await page.locator('#tableImportDialog').waitFor({ state: 'visible' });
      await page.waitForFunction(() => document.querySelector('#tableImportConfirm') && !document.querySelector('#tableImportConfirm').disabled);
      await shot(`0${period + 1}-period-${period}-preview.png`);
      const imported = await responseTo('/api/batches/import', () => page.locator('#tableImportConfirm').click());
      assert.equal(imported.total, total);
      await poll(() => api('/api/batches'), data => {
        const batch = data.batches.find(item => item.batch_id === imported.batch_id);
        return batch && batch.suggested + batch.failed === batch.total;
      }, '批次建议未生成完');
      let rows = (await records(imported.batch_id)).items;
      assert.equal(rows.filter(item => item.reviewed).length, inherited);
      await page.locator('#reviewBatchFilter').waitFor({ state: 'attached' });
      assert.equal(await page.locator('#reviewBatchFilter').inputValue(), imported.batch_id);
      await assertStage(2);
      assert.equal(await page.getByRole('link', { name: '导出最终结果', exact: true }).count(), 0);
      await page.locator('[data-record-id]').first().waitFor();
      await page.getByRole('button', { name: '模型训练', exact: true }).click();
      await page.getByRole('heading', { name: '模型训练', exact: true }).waitFor();
      await page.getByRole('button', { name: '刷新模型状态', exact: true }).waitFor();
      await daily().click();
      await page.locator('#reviewDetail h2').waitFor();
      assert.equal(await page.locator('#reviewBatchFilter').inputValue(), imported.batch_id);
      assert.ok(await page.locator('[data-record-id]').count() > 0, '从训练返回未完成批次必须恢复待核对队列');
      assert.ok(!page.url().includes('#home?batch='), '有批次时应恢复核对路由，而非停在home状态');
      await assertStage(2);
      report.checks.push(`第${period}期未完成时往返训练页，恢复待核对记录后继续批量/逐条保存`);
      await page.getByRole('button', { name: '常规项批量确认', exact: true }).click();
      const bulk = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'bulk', page_size: 100, knowledge_base: kb }))).items;
      if (bulk.length) {
        await page.getByLabel('勾选本页常规项').check();
        await page.locator('#bulkReviewer').fill(reviewer);
        const saved = await responseTo('/bulk-review', () => page.getByRole('button', { name: '确认所选常规项', exact: true }).click());
        assert.equal(saved.accepted.length, bulk.length); assert.equal(saved.skipped.length, 0);
      }
      await page.getByRole('button', { name: '逐条核对', exact: true }).click();
      const individual = (await api('/api/records?' + new URLSearchParams({ batch_id: imported.batch_id, status: 'individual', page_size: 100, knowledge_base: kb }))).items;
      if (period === 1 && individual.length > 1) {
        await selectRecord(individual[0].id); await page.locator('#reviewNote').fill('第一条独立草稿');
        await selectRecord(individual[1].id); await page.locator('#reviewNote').fill('第二条独立草稿');
        await selectRecord(individual[0].id); assert.equal(await page.locator('#reviewNote').inputValue(), '第一条独立草稿');
        report.checks.push('逐条核对切换记录后，说明草稿仍在各自记录中');
      }
      for (const row of individual) {
        await selectRecord(row.id);
        const target = row.external_id === 'CRM-001' ? ['L1 公开', '客服电话']
          : row.external_id === 'CRM-002' || row.external_id === 'CRM-005' ? ['L2 内部', '运营统计'] : ['L3 敏感', '电子邮箱'];
        await page.locator(`[data-select-label="${target[0]}"]`).click();
        await page.locator('#finalAssetCategory').fill(target[1]);
        await page.locator('#reviewerInput').fill(reviewer);
        await page.locator('#reviewNote').fill('验收核对：按澄禾零售CRM制度确认类别和级别。');
        await responseTo(`/api/records/${row.id}/review`, () => page.locator('#saveReviewButton').click());
      }
      await page.locator('#workflowPublisher').waitFor(); await assertStage(3);
      assert.equal(await page.getByRole('link', { name: '导出最终结果', exact: true }).count(), 0, '全审完但未保存时，仍不冒充最终结果');
      await page.locator('#workflowPublisher').fill(reviewer);
      await responseTo('/publish', () => page.getByRole('button', { name: '保存本期结果', exact: true }).click());
      const finalLink = page.getByRole('link', { name: '导出最终结果', exact: true }); await finalLink.waitFor();
      const downloadPromise = page.waitForEvent('download'); await finalLink.click();
      await (await downloadPromise).saveAs(path.join(output, `CRM-period-${period}-final.csv`));
      const exported = await fs.readFile(path.join(output, `CRM-period-${period}-final.csv`), 'utf8');
      for (const row of rows) assert.ok(exported.includes(row.external_id));
      assert.ok(exported.includes(reviewer));
      await shot(`period-${period}-saved-export.png`);
      await page.getByRole('button', { name: '已确认', exact: true }).click();
      rows = (await records(imported.batch_id)).items;
      for (const row of rows.filter(item => item.governance.protection_status !== 'applied')) {
        await selectRecord(row.id);
        await page.getByLabel('谁做的', { exact: true }).fill(reviewer);
        await page.getByLabel('做了什么（可填工单号）', { exact: true }).fill('验收模拟：核对原系统授权，不操作真实业务系统。');
        await responseTo('/protection/', () => page.getByRole('button', { name: '保存检查记录', exact: true }).click());
      }
      const finalRows = (await records(imported.batch_id)).items;
      for (const row of finalRows) assert.ok(row.reviewed && row.human_label && row.reviewer);
      report.periods.push({ period, batch_id: imported.batch_id, records: total, inherited, bulk: bulk.length, individual: individual.length, exported: true });

      // Merely visiting the training page must not train anything or lose the current batch.
      await page.getByRole('button', { name: '模型训练', exact: true }).click();
      await page.getByRole('heading', { name: '模型训练', exact: true }).waitFor();
      await page.getByRole('button', { name: '刷新模型状态', exact: true }).waitFor();
      assert.deepEqual(report.training_requests, []);
      await shot(`period-${period}-training-separate.png`);
      await daily().click();
      await page.locator('#reviewBatchFilter').waitFor({ state: 'attached' });
      assert.equal(await page.locator('#reviewBatchFilter').inputValue(), imported.batch_id);
      assert.equal(await page.getByRole('link', { name: '导出最终结果', exact: true }).count(), 1);
      await page.locator('[data-record-id]').first().waitFor();
      assert.equal(await page.locator('.review-modes [aria-pressed=true]').innerText(), '已确认');
      assert.ok(await page.locator('[data-record-id]').count() > 0, '已完成批次返回后应显示已确认记录，不能停在空队列');
      report.checks.push(`第${period}期：上传→建议→核对→保存→最终导出；训练页只读，返回保留当前批次`);

      await page.getByRole('button', { name: '返回清单首页', exact: true }).click();
      await page.getByRole('button', { name: '上传 Excel / CSV', exact: true }).waitFor();
      await assertStage(1);
      const existing = page.locator('.recent-work li').filter({ hasText: period === 1 ? '第一期' : '第二期' });
      await existing.getByRole('button', { name: '查看结果', exact: true }).click();
      await page.locator('#reviewBatchFilter').waitFor({ state: 'attached' });
      assert.equal(await page.locator('#reviewBatchFilter').inputValue(), imported.batch_id);
      await page.getByRole('button', { name: '返回清单首页', exact: true }).click();
    }
    const batchesBefore = (await api('/api/batches')).batches.filter(item => item.knowledge_base === kb).length;
    await page.locator('input[accept=".xlsx,.csv"]').setInputFiles(path.join(fixture, '07-企业原表导入示例.xlsx'));
    await page.waitForFunction(() => document.querySelector('#tableImportConfirm') && !document.querySelector('#tableImportConfirm').disabled);
    assert.equal(await page.locator('#tableImportHeaderRow').inputValue(), '3');
    assert.equal(await page.locator('#tableImportSheet').inputValue(), 'CRM资产清单');
    await page.locator('#tableImportCancel').click();
    assert.equal((await api('/api/batches')).batches.filter(item => item.knowledge_base === kb).length, batchesBefore);
    report.checks.push('Excel原表工作表/表头预览可用，取消后不创建批次；已保存批次可从首页继续');
    const lastBatch = report.periods.at(-1).batch_id;
    await page.goto(url.origin + '/?view=review&batch=' + lastBatch);
    await page.locator('#reviewBatchFilter').waitFor({ state: 'attached' });
    assert.equal(await page.locator('#reviewBatchFilter').inputValue(), lastBatch);
    await assertStage(3);
    await page.locator('[data-record-id]').first().waitFor();
    await page.goto(url.origin + '/?view=home&batch=' + lastBatch);
    await page.locator('#reviewDetail h2').waitFor();
    assert.equal(await page.locator('#reviewBatchFilter').inputValue(), lastBatch);
    assert.equal(await page.locator('.review-modes [aria-pressed=true]').innerText(), '已确认');
    await assertStage(3);
    report.checks.push('刷新、旧review批次链接和旧home?batch链接都能恢复记录并进入连续流程');
    await poll(() => api('/api/tasks'), data => data.tasks.every(task => task.status === 'completed'), '审核后台任务未全部完成');
    assert.deepEqual(report.training_requests, []); assert.deepEqual(report.page_errors, []);
    report.checks.push('全过程零训练POST请求，审核后台任务全部完成，零页面脚本错误');
    await shot('final-continuous-workspace.png');
    report.completed_at = new Date().toISOString();
    await fs.writeFile(path.join(output, 'acceptance.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
  } catch (error) {
    report.failure = error.message;
    await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true }).catch(() => {});
    await fs.writeFile(path.join(output, 'failure.txt'), error.stack + '\n' + await page.locator('body').innerText());
    await fs.writeFile(path.join(output, 'acceptance.json'), JSON.stringify(report, null, 2));
    throw error;
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
