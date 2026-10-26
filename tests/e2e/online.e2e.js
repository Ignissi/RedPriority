// End-to-end on the served screen: the models feed the screen, the screen's RedEngine equals the server's (also on the
// language model's words), the language model is visible — or its absence is, the client walks a path to the money, a new
// business lands in manual review, the bank approves it from the conveyor.
// node tests/e2e/online.e2e.js http://localhost:8010 [http://127.0.0.1:8099 — the fake LLM's control, to test its absence]
const { chromium } = require('playwright');

const BASE = process.argv[2] || 'http://localhost:8010';
const FAKE = process.argv[3] || null;
const DEMO_INN = { ceh: '7700000007', zerno: '772900000014', polka: '7703000011' };
let fails = 0;
const ok = (c, msg) => { console.log((c ? '  ✓ ' : '  ✗ ') + msg); if (!c) fails++; };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(BASE + '/');
  await page.waitForFunction(() => window.__RPO && window.__RPO.on && window.__RP.CO.ml, null, { timeout: 30000 });

  console.log('The models feed the screen');
  const ml = await page.evaluate(async () => (await (await fetch('/api/companies/7700000007/model')).json()));
  const s = await page.evaluate(() => Object.fromEntries(Object.entries(__RP.S).map(([k, v]) => [k, [v.p, v.days]])));
  ok(Object.keys(ml.steps).every(k => s[k][0] === ml.steps[k].p && s[k][1] === ml.steps[k].days), 'M2: every step of Цех № 7 carries the model’s odds and days');
  const same = await page.evaluate(m => JSON.stringify(__RP.ML_BAKED.ceh.appr) === JSON.stringify(m.appr) && JSON.stringify(__RP.ML_BAKED.ceh.eff) === JSON.stringify(m.eff), ml);
  ok(same, 'M1 formula and M3 curves: the baked screen and the server agree');
  const llm = await page.evaluate(async () => (await (await fetch('/api/ai/status')).json()));
  console.log('    language model:', JSON.stringify(llm));

  console.log('RedEngine parity: screen vs server, on the model numbers');
  let n = 0, bad = [];
  for (const co of ['ceh', 'zerno', 'polka']) {
    await page.click(`#coSw [data-co="${co}"]`);
    await page.waitForFunction(inn => __RPO.mlInn === inn && __RP.CO.ml && __RP.CO.id, DEMO_INN[co]);
    await page.waitForTimeout(150);
    const res = await page.evaluate(async ({ co, inn, aiOn }) => {
      const tok = (await (await fetch('/api/auth/client', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inn }) })).json()).token;
      const out = [];
      const what = __RP.CO.whats;
      const post = (u, b) => fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok }, body: JSON.stringify(b) }).then(r => r.json());
      for (const type of ['equipment', 'working', 'expand', 'tender', 'gap']) {
        // a goal in the client's own words with the language model's answer (when the model is on the stand)
        const AIW = 'Маникюрный стол';
        if (aiOn) {
          Object.assign(__RP.G, { type, what: AIW });
          const g = await post('/api/ai/goal', { inn, type, what: AIW }), st = await post('/api/ai/steps', { inn, type, what: AIW });
          if (g.state === 'ok') __RP.GOAL_AI[__RP.goalKey()] = { props: g.props, type_hint: g.type_hint, model: g.model, labels: g.labels, reasons: g.reasons, reason_labels: g.reason_labels };
          if (st.state === 'ok') __RP.STATION_TXT[__RP.goalKey()] = { rows: st.rows, model: st.model };
        }
        for (const amount of [600000, 2500000, 6000000, 15000000, 60000000])
          for (const client of [true, false])
            for (const prio of ['balance', 'speed', 'cost'])
              for (const [maxPay, w] of [[null, what[type][0]], [60000, what[type][0]], [null, 'Печки'], ...(aiOn ? [[null, AIW]] : [])]) {   // demo goal · own words read by the model, no named steps · own words with the model's steps
                Object.assign(__RP.G, { type, what: w, amount, deadline: 45, maxPay, client, stmt: false, noCol: false, noLease: false, why: null, over: {} });
                Object.assign(__RP.ST, { prio, op: null, xi: 0, pin: null, refused: false, gain: null });
                let k = __RP.goalKey();
                if (w === 'Печки' && !__RP.GOAL_AI[k]) {   // own words: the screen does not plan them until the model has read the goal
                  const g = await post('/api/ai/goal', { inn, type, what: w });
                  if (g.state === 'ok') __RP.GOAL_AI[k] = { props: g.props, type_hint: g.type_hint, model: g.model, valid: g.valid !== false, labels: g.labels, reasons: g.reasons, reason_labels: g.reason_labels };
                }
                const ai = { goal: !!__RP.GOAL_AI[k], steps: !!__RP.STATION_TXT[k] };
                const pl = __RP.plan();
                const r = await post('/api/plan', { inn, goal: { type, what: w, amount, deadline: 45, maxPay }, state: { prio, ai }, client });
                const d = r.decision;
                const a = [pl.op, pl.red && pl.red.key, pl.red && Math.round(pl.red.days), pl.red && pl.red.P];
                const b = [d.op, d.red && d.red.key, d.red && Math.round(d.red.days), d.red && d.red.P];
                const xa = pl.op === 'xfer' && __RP.XFER ? __RP.XFER.a : null, xb = d.op === 'xfer' && d.xfer ? d.xfer.a : null;   // a transfer: the same station sum on both sides
                out.push({ same: a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && Math.abs((a[3] || 0) - (b[3] || 0)) < 1e-9 && xa === xb, case: [co, type, amount, client, prio, maxPay, w], a, b });
              }
      }
      return out;
    }, { co, inn: DEMO_INN[co], aiOn: llm.state === 'ok' });
    n += res.length; bad = bad.concat(res.filter(r => !r.same));
  }
  ok(bad.length === 0, `${n - bad.length}/${n} plans identical (op, path, days, P)`);
  bad.slice(0, 5).forEach(b => console.log('    ', JSON.stringify(b)));

  console.log('The language model on the screen');
  await page.click('#coSw [data-co="ceh"]');
  await page.evaluate(() => __RP.go(1));
  await page.fill('#gWhat', 'Маникюрный стол');
  if (llm.state === 'ok') {
    await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()] && __RP.STATION_TXT[__RP.goalKey()], null, { timeout: 180000 });
    const byAi = await page.$$eval('#pchips1 [data-src="ИИ"]', es => es.length);
    ok(byAi === 6, `the goal’s six properties are read by the model (${byAi}/6)`);
    // the buttons are the model's words for this goal, on the plate and in its menu — not the stock phrases
    const plate = await page.$$eval('#pchips1 .pchip-t', es => es.map(e => e.textContent));
    await page.click('#pchips1 [data-k="form"]');
    const menu = await page.$$eval('#pmenu button[data-v]', es => es.map(e => e.textContent));
    await page.click('#p1 h1, body', { position: { x: 5, y: 5 } }).catch(() => {});
    ok(plate.some(t => /Маникюрный стол в собственность/.test(t)) && menu.some(t => /Работы и запуск/.test(t)), `plates and menu in the model’s words: ${plate.join(' · ')} / ${menu.slice(0, 2).join(' · ')}`);
    await page.evaluate(() => { __RP.G.amount = 20000000; __RP.go(2); });
    await page.waitForFunction(() => document.getElementById('ctabar').classList.contains('on'), null, { timeout: 15000 });
    await page.waitForFunction(() => !__RP.lastPl || __RP.lastPl.op !== 'xfer' || document.getElementById('why3').textContent.length > 0, null, { timeout: 15000 });
    const why3 = await page.evaluate(() => document.getElementById('why3').textContent);
    const x = await page.evaluate(() => __RP.lastPl && __RP.lastPl.op);
    ok(x !== 'xfer' || /ИИ/.test(why3), `the transfer cards say who named the steps (${x}): ${why3.slice(0, 90)}`);
    await page.waitForFunction(() => __RP.AI.state !== 'wait', null, { timeout: 60000 });   // «думает…» is a moment, not a state to assert on
    const foot = await page.textContent('#rpAi');
    ok(/ИИ/.test(foot) && /на связи/.test(foot), 'footer: ' + foot.trim());
    if (FAKE) {
      await fetch(FAKE + '/__mode', { method: 'POST', body: JSON.stringify({ mode: 'absent' }) });
      // a goal nobody has read yet (the server keeps answers between runs): «Кресло барбера» + a fresh word
      await page.evaluate(w => { __RP.G.what = w; __RP.go(1); __RP.go(2); }, 'Кресло барбера ' + ['вишнёвое', 'дубовое', 'кожаное', 'синее', 'складное', 'высокое'][Date.now() % 6] + ' ' + ['малое', 'большое', 'новое', 'старое'][Math.floor(Date.now() / 7) % 4]);
      await page.waitForFunction(() => /недоступен/.test(document.getElementById('rpAi').textContent), null, { timeout: 30000 });
      const pend = await page.evaluate(() => ({ p: !!(__RP.lastPl && __RP.lastPl.pending), t: document.getElementById('p2Title').textContent, s: document.getElementById('p2Sub').textContent }));
      const mapOff = await page.evaluate(() => getComputedStyle(document.querySelector('#p2 .stage-wrap')).display === 'none');
      ok(pend.p && mapOff && /прочитает ИИ/.test(pend.t) && /недоступн/.test(pend.s), `the model is gone → a goal in own words waits, no route and no old map: «${pend.t}» · ${pend.s.slice(0, 60)}`);
      // an answer that does not pass the checks is not asked again and again: the one model must not stay busy forever
      await fetch(FAKE + '/__mode', { method: 'POST', body: JSON.stringify({ mode: 'garbage' }) });
      let asks = 0; const count = r => { if (/\/api\/ai\/(goal|steps)$/.test(r.url())) asks++; }; page.on('request', count);
      await page.evaluate(w => { __RP.G.what = w; __RP.go(1); __RP.go(2); }, 'Сушилка для досок ' + Date.now() % 997);
      await page.waitForTimeout(12000); page.off('request', count);
      ok(asks <= 4, `a failing answer is asked once, not in a loop: ${asks} requests in 12 s`);
      await fetch(FAKE + '/__mode', { method: 'POST', body: JSON.stringify({ mode: 'good' }) });
      // noise is not a goal: the model says so, the screen asks to clarify instead of planning
      await page.evaluate(() => __RP.go(1));
      await page.fill('#gWhat', 'ыыыыы');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 60000 });
      await page.click('#goalForm button[type=submit]');
      const inv = await page.evaluate(() => ({ page: __RP.ST.page, w: document.getElementById('pchipsW').textContent }));
      ok(inv.page === 1 && /не понял/.test(inv.w), `noise → «${inv.w.trim()}», the client stays on the goal`);
      await page.fill('#gWhat', 'Кресло барбера');
      // a new direction: the model says the goal is not about this business — one click confirms it and the route is built
      await page.evaluate(() => __RP.go(1));
      await page.fill('#gWhat', 'Поле для гольфа');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 60000 });
      await page.waitForSelector('#pNewDir', { timeout: 10000 });
      const reasons = await page.$$eval('#gWhy .chip', es => es.map(e => e.textContent));
      ok(reasons.join() === 'Новое направление,Новый район', `the reasons are the model's for this goal: ${reasons.join(', ')}`);
      await page.click('#goalForm button[type=submit]');
      await page.waitForFunction(() => __RP.ST.page === 2 && __RP.lastPl && __RP.lastPl.unrelated, null, { timeout: 15000 });
      await page.click('#ctaB');
      await page.waitForFunction(() => __RP.lastPl && __RP.lastPl.red && !__RP.lastPl.pending, null, { timeout: 15000 });
      ok(true, 'new direction: the question, one click «Да, это новое направление», then the route');
      // the tile is compared in code: a goods word on the equipment tile → the line names the right tile with the model's why,
      // «переключить» or «оставить»; «оставить» → the second reading under the confirmed tile, and the line goes away
      await page.evaluate(() => __RP.go(1)); await page.click('.gtile[data-g="equipment"]');
      await page.fill('#gWhat', 'Флаг einz zwei drei');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 60000 }); await page.waitForTimeout(300);
      const tileLine = await page.textContent('#pchipsW');
      ok(/Похоже, это «Товар и сырьё» \(флаги на продажу\)/.test(tileLine) && /переключить/.test(tileLine) && /оставить/.test(tileLine), `tile verdict by the code, with the model’s why: ${tileLine.trim().slice(0, 90)}`);
      await page.click('#pKeep');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()] && __RP.GOAL_AI[__RP.goalKey()].valid === false, null, { timeout: 60000 }); await page.waitForTimeout(300);
      const kept = await page.evaluate(() => ({ line: document.getElementById('pchipsW').textContent, hidden: document.getElementById('pchipsW').hidden, t: __RP.GOAL_AI[__RP.goalKey()].type_hint, tile: __RP.G.type }));
      ok(!kept.hidden && /не понял/.test(kept.line) && kept.t === 'working', '«оставить» cannot turn a flag into equipment: asks for clarification');
      // an ambiguous product name: the model’s one question, a provisional reading, and the route is still built
      await page.fill('#gWhat', 'Печеньки');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 60000 }); await page.waitForTimeout(300);
      const askLine = await page.textContent('#pchipsW');
      await page.click('#goalForm button[type=submit]');
      await page.waitForFunction(() => __RP.ST.page === 2 && __RP.lastPl && __RP.lastPl.red, null, { timeout: 30000 });
      ok(/ИИ уточняет: Закупить сырьё или купить оборудование/.test(askLine) && /в поле «Что именно»/.test(askLine), `ambiguous → the question is shown and the route is built: ${askLine.trim().slice(0, 80)}`);
      await page.evaluate(() => __RP.go(1));
      // «Свой бизнес»: the jury describes a business, the model places it, the server computes its models
      await page.evaluate(() => __RP.go(1));
      await page.click('#coOwn'); await page.fill('#coOwnA', 'Винодельня в Крыму'); await page.fill('#coOwnR', '1800000'); await page.click('#coOwnB');
      await page.waitForFunction(() => __RP.CO.custom && __RP.CO.ml, null, { timeout: 30000 });
      const own = await page.evaluate(() => ({ name: __RP.CO.name, inn: __RPO.synthetic && __RPO.synthetic.inn, sub: document.getElementById('coOwnS').textContent }));
      ok(/^98\d{8}$/.test(own.inn) && /производство/.test(own.sub), `own business: ${own.name} · ${own.sub.slice(0, 80)}`);
      await page.fill('#gWhat', 'Погреб для вина');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()], null, { timeout: 60000 });
      await page.click('#goalForm button[type=submit]');
      await page.waitForFunction(() => __RP.ST.page === 2 && __RP.lastPl && __RP.lastPl.red, null, { timeout: 30000 });
      const r2 = await page.evaluate(async () => { const pl = __RP.lastPl, inn = __RPO.synthetic.inn;
        const tk = (await (await fetch('/api/auth/client', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inn }) })).json()).token;
        const d = await (await fetch('/api/plan', { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tk },
        body: JSON.stringify({ inn: __RPO.synthetic.inn, goal: { type: __RP.G.type, what: __RP.G.what, amount: __RP.G.amount, deadline: __RP.G.deadline }, state: { prio: __RP.ST.prio, op: __RP.ST.op, xi: __RP.ST.xi || 0, ai: { goal: true, steps: !!__RP.STATION_TXT[__RP.goalKey()] } } }) })).json();
        return { a: [pl.op, pl.red.key], b: d.decision ? [d.decision.op, d.decision.red && d.decision.red.key] : [d.detail] }; });
      ok(JSON.stringify(r2.a) === JSON.stringify(r2.b), `own business: the same route on the screen and the server (${r2.a.join(' ')} / ${r2.b.join(' ')})`);
      await page.evaluate(() => __RP.go(1)); await page.click('#coSw [data-co="ceh"]');
    }
  } else {
    await page.evaluate(() => { __RP.G.amount = 20000000; __RP.go(2); });
    await page.waitForFunction(() => document.getElementById('ctabar').classList.contains('on'), null, { timeout: 15000 });
    const foot = await page.textContent('#rpAi');
    ok(/ИИ/.test(foot) && /(недоступен|не подключён)/.test(foot), 'no model on the stand — the footer says it: ' + foot.trim());
  }
  await page.evaluate(() => { const C = __RP.CO; Object.assign(__RP.G, { type: C.def.type, what: C.whats[C.def.type][0], amount: C.def.amount, deadline: C.def.deadline, maxPay: C.def.maxPay, why: C.def.why, client: true, over: {} });
    Object.assign(__RP.ST, { op: null, xi: 0, pin: null, prio: 'balance' }); __RP.syncGoalForm(); __RP.go(1); });

  console.log('Client: Цех № 7, the RedPriority path to the money');
  await page.click('#coSw [data-co="ceh"]');
  await page.waitForFunction(() => __RPO.mlInn === '7700000007');
  await page.evaluate(() => __RP.go(2));
  await page.waitForFunction(() => document.getElementById('ctabar').classList.contains('on') && !document.getElementById('ctaB').disabled, null, { timeout: 15000 })
    .catch(async e => { console.log('    state:', JSON.stringify(await page.evaluate(() => ({ what: __RP.G.what, type: __RP.G.type, co: __RP.CO.id, page: __RP.ST.page, intro: __RP.ST.intro, pending: !!(__RP.lastPl && __RP.lastPl.pending), op: __RP.lastPl && __RP.lastPl.op, on: document.getElementById('ctabar').classList.contains('on'), dis: document.getElementById('ctaB').disabled, t: document.getElementById('ctaT').textContent, ai: __RP.AI.state })))); throw e; });
  await page.click('#ctaB');
  await page.waitForFunction(() => __RPO.app && ['approved', 'route_offered', 'manual_review'].includes(__RPO.app.status), null, { timeout: 15000 });
  const st1 = await page.evaluate(() => [__RPO.app.status, __RPO.app.route_key, __RP.chosen().key, __RPO.app.number]);
  ok(st1[0] === 'approved' || st1[0] === 'route_offered', `${st1[3]}: conveyor passed to «${st1[0]}»`);
  ok(st1[1] === st1[2], `server fixed the same path as the screen (${st1[1]})`);
  for (let i = 0; i < 8; i++) {
    const b = await page.$('#slist [data-done]');
    if (!b) break;
    await b.click(); await page.waitForTimeout(250);
  }
  await page.waitForFunction(() => __RPO.app && ['conditions_confirmed', 'in_progress'].includes(__RPO.app.status), null, { timeout: 10000 });
  const tags = await page.$$eval('#slist .spill2', els => els.map(e => e.textContent));
  ok(tags.some(t => t === 'У банка' || t === 'Подтверждено'), `steps show the bank’s side: ${tags.join(', ')}`);
  await page.waitForFunction(() => __RPO.app.status === 'conditions_confirmed', null, { timeout: 12000 });
  await page.evaluate(() => __RP.go(4));
  await page.waitForFunction(() => document.getElementById('ctabar').classList.contains('on'));
  await page.click('#ctaB');
  await page.waitForFunction(() => __RPO.app.status === 'disbursed', null, { timeout: 12000 });
  const pillT = await page.textContent('#rpSt');
  ok(/Деньги отправлены/.test(pillT), `status pill: «${pillT.trim()}»`);
  await page.click('#ovClose').catch(() => {});
  await page.click('#rpSt');
  const dr = await page.textContent('#rpDr');
  ok(/История/.test(dr) && /Путь сверен/.test(dr), 'drawer: conveyor line, history, path verified by the server');
  ok(!/PD|аппетит|SHAP/.test(dr), 'the client does not see the bank’s risk numbers');
  await page.click('#rpDr [data-act="close"]');

  console.log('New business by INN: Склад-М goes to a manager');
  await page.evaluate(() => __RP.go(1));
  await page.click('.who [data-who="new"]');
  await page.click('#rpInn [data-inn="7700000077"]');
  await page.waitForFunction(() => __RP.CO.id === '7700000077' && __RPO.mlInn === '7700000077' && __RP.CO.ml, null, { timeout: 15000 });
  const found = await page.textContent('#coFound');
  ok(/Склад-М/.test(found), `found by INN: ${found.trim().slice(0, 70)}`);
  await page.evaluate(() => __RP.go(2));
  await page.waitForFunction(() => document.getElementById('ctabar').classList.contains('on') && !document.getElementById('ctaB').disabled, null, { timeout: 15000 });
  await page.click('#ctaB');
  await page.waitForFunction(() => __RPO.app && __RPO.app.company.inn === '7700000077' && !__RPO.app.transient, null, { timeout: 15000 });
  const st2 = await page.evaluate(() => [__RPO.app.status, __RPO.app.route_key === __RP.chosen().key, __RPO.app.number]);
  ok(st2[0] === 'manual_review', `${st2[2]}: «${st2[0]}» (tax debt + bureau overdues)`);
  ok(st2[1], 'the path of a found company is the same on the server');

  console.log('Bank: the conveyor, the card, the decision');
  await page.click('.lensw [data-l="bank"]');
  await page.waitForSelector('#rpq form.rpq-login');
  await page.click('#rpq form.rpq-login button[type="submit"]');
  await page.waitForSelector('#rpq tr[data-id]');
  const rows = await page.$$eval('#rpq tr[data-id]', t => t.length);
  ok(rows >= 6, `queue: ${rows} applications (seeded + ours)`);
  const myId = await page.evaluate(() => __RPO.app.id);
  await page.click(`#rpq tr[data-id="${myId}"]`);
  await page.waitForSelector('#rpq .rpq-dh');
  const cardT = await page.textContent('#rpq .rpq-d');
  ok(/PD — риск невозврата/.test(cardT) && /SHAP/.test(cardT) && /повышает риск/.test(cardT) && /ФНС/.test(cardT) && /RedEngine/.test(cardT), 'card: checks, PD with SHAP, RedEngine moves');
  await page.click('#rpq [data-a="take"]');
  await page.waitForFunction(() => __RPO.card && __RPO.card.assignee);
  await page.click('#rpq [data-a="approve"]');
  await page.waitForFunction(() => __RPO.card && __RPO.card.status !== 'manual_review', null, { timeout: 5000 });
  const st3 = await page.evaluate(() => __RPO.card.status);
  ok(st3 === 'route_offered' || st3 === 'approved', `manager approved → «${st3}»`);
  await page.waitForFunction(() => __RPO.app.status === 'route_offered' || __RPO.app.status === 'approved', null, { timeout: 6000 });
  ok(true, 'the client side saw the decision without a reload');

  console.log('Phone width');
  await page.setViewportSize({ width: 390, height: 844 });
  for (const p of [1, 'B']) {
    await page.evaluate(p => __RP.go(p), p);
    await page.waitForTimeout(400);
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    ok(w[0] <= w[1], `page ${p}: no horizontal scroll (${w[0]} ≤ ${w[1]})`);
  }

  ok(errors.length === 0, 'no errors in the console' + (errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''));
  await browser.close();
  console.log(fails ? `\n${fails} FAILED` : '\nALL PASSED');
  process.exit(fails ? 1 : 0);
})().catch(e => { console.error(e); process.exit(1); });
