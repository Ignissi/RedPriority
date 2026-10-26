// Wiring checks against fake_llm.js. These do not measure the real Qwen's semantic quality.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const BASE = process.argv[2] || 'http://127.0.0.1:8000';
(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = []; page.on('pageerror', e => errors.push(e.message));
    await page.goto(BASE);
    await page.waitForFunction(() => window.__RPO?.on && __RP.CO.ml);
    const mismatchPlans = await page.evaluate(async () => {
      const inn = '7700000007';
      const token = (await (await fetch('/api/auth/client', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inn }) })).json()).token;
      const post = (path, data) => fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + token }, body: JSON.stringify(data) }).then(r => r.json());
      const results = [];
      for (const what of ['Второй этаж', 'Станок ЧПУ']) for (const type of ['equipment', 'working', 'expand', 'tender', 'gap']) {
        Object.assign(__RP.G, { type, what, amount: 3000000, deadline: 45, over: {}, maxPay: null, why: null, noCol: false, noLease: false, client: true, stmt: false });
        Object.assign(__RP.ST, { prio: 'balance', op: null, pin: null, xi: 0, refused: false, gain: null });
        __RP.GOAL_AI[__RP.goalKey()] = await post('/api/ai/goal', { inn, type, what });
        delete __RP.STATION_TXT[__RP.goalKey()];
        const a = __RP.plan();
        const b = (await post('/api/plan', { inn, goal: { type, what, amount: 3000000, deadline: 45 }, state: { ai: { goal: true, steps: false } } })).decision;
        results.push({ what, type, same: a.red?.key === b.red?.key && Math.abs(a.red.P - b.red.P) < 1e-9,
          lease: what === 'Второй этаж' && a.red?.ids.includes('ls') });
      }
      return results;
    });
    assert.ok(mismatchPlans.every(x => x.same && !x.lease), JSON.stringify(mismatchPlans));
    console.log('PASS 10 category-mismatch routes agree with the API; premises never become leasing');
    await page.click('#coSw [data-co="ceh"]');
    await page.click('.gtile[data-g="equipment"]');
    await page.fill('#gWhat', 'Флаги для продажи');
    await page.waitForSelector('#pSwitch');
    await page.click('#pSwitch');
    await page.waitForFunction(() => __RP.G.type === 'working' && __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 15000 });
    assert.equal(await page.locator('#pSwitch').count(), 0);
    console.log('PASS category switch starts the cached interpretation immediately');

    let releaseOld;
    await page.route('**/api/ai/steps', async route => {
      const body = route.request().postDataJSON();
      if (body.what === 'Печеньки' && !body.confirm && !releaseOld) {
        const response = await route.fetch();
        const data = await response.json();
        data.rows[0].what = 'Устаревшее чтение первой плитки';
        await new Promise(resolve => { releaseOld = resolve; });
        await route.fulfill({ json: data });
      } else await route.continue();
    });
    await page.click('.gtile[data-g="equipment"]');
    await page.fill('#gWhat', 'Печеньки');
    await page.waitForSelector('#pKeep');
    assert.match(await page.textContent('#pchipsW'), /ИИ уточняет/);
    await page.evaluate(() => { __RP.G.over = { form: 'liq', pledge: 'none' }; });
    await page.click('#pKeep');
    await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()]?.confirmed && __RP.STATION_TXT[__RP.goalKey()], null, { timeout: 20000 });
    const kept = await page.evaluate(() => ({ props: __RP.GP(), overrides: __RP.G.over, tile: __RP.G.type }));
    assert.equal(kept.props.form, 'asset');
    assert.deepEqual(kept.overrides, {});
    assert.equal(kept.tile, 'equipment');
    assert.ok(releaseOld); releaseOld();
    await page.waitForFunction(() => Object.keys(__RPO.aiWait).length === 0, null, { timeout: 10000 });
    assert.doesNotMatch(await page.evaluate(() => JSON.stringify(__RP.STATION_TXT[__RP.goalKey()])), /Устаревшее чтение/);
    assert.equal(await page.evaluate(() => __RP.AI.state), 'ok');
    console.log('PASS confirmed intent clears old corrections and ignores a late unconfirmed response');

    await page.fill('#gWhat', 'ыыыыы хелп!!!!');
    await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()]?.valid === false);
    await page.waitForFunction(() => __RP.STATION_TXT[__RP.goalKey()]);
    assert.equal(await page.locator('#pchips1 .pchip').count(), 0);
    assert.equal(await page.locator('#gWhy .chip').count(), 0);
    assert.deepEqual(await page.evaluate(() => __RP.STATION_TXT[__RP.goalKey()].rows), []);
    await page.click('#goalForm button[type="submit"]');
    assert.equal(await page.evaluate(() => __RP.ST.page), 1);
    console.log('PASS invalid input has no buttons, reasons, steps or route');

    const bypass = await page.evaluate(() => {
      __RP.G.what = 'Цель ещё не прочитана';
      __RP.G.over = { form: 'asset', split: 'none', repeat: 'once', effect: 'rev', lag: '0', pledge: 'self' };
      return { pending: __RP.GP().pending, red: __RP.plan().red };
    });
    assert.ok(bypass.pending && !bypass.red);
    console.log('PASS manual properties cannot bypass an unfinished semantic gate');

    await page.setViewportSize({ width: 390, height: 900 });
    for (const type of ['equipment', 'working', 'expand', 'tender', 'gap']) {
      await page.hover(`.gtile[data-g="${type}"]`);
      const width = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
      assert.ok(width[0] <= width[1], `${type} tooltip overflows (${width})`);
    }
    assert.deepEqual(errors, []);
    console.log('PASS all five tooltips fit the narrow viewport; no JS errors');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
