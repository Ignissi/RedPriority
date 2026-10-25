// Runs the browser's RedEngine on a grid of goals and writes the decisions: tests/test_parity.py checks the Python
// RedEngine (the API's authority) gives the same answer on every case.
// usage: node tests/e2e/dump_golden.js <page-with-test-hook.html> tests/golden/engine_cases.json
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + require('path').resolve(process.argv[2]));
  const cases = await p.evaluate(() => {
    const R = window.__rp, out = [];
    // a goal the language model understood: its words for the steps and its reading of the properties — fixed here, so both
    // engines are checked on exactly the same answer (the numbers are still the engine's)
    const AI_ROWS = [
      { op: 'bottleneck', what: 'Второе рабочее место мастера', short: 'Второе место', why: 'Мастер не простаивает в часы пик — больше клиентов за день.', fit: ['orders', 'speed'] },
      { op: 'rent', what: 'Аренда стола с выкупом', short: 'Аренда с выкупом', why: 'Стол работает сразу, выкуп — из выручки.', fit: ['new'] },
      { op: 'used', what: 'Стол с витрины у дилера', short: 'Стол с витрины', why: 'Та же модель дешевле — салон запускается раньше.', fit: ['replace'] },
      { op: 'demand', what: 'Предзапись постоянных клиенток', short: 'Предзапись', why: 'Запись на месяц вперёд подтверждает спрос до покупки.', fit: ['orders'] },
    ];
    const AI_PROPS = { form: 'asset', split: 'none', repeat: 'once', effect: 'rev', lag: '1', pledge: 'self' };
    const CUSTOM_PROPS = { form: 'asset', split: 'stages', repeat: 'once', effect: 'save', lag: '3', pledge: 'self' };   // how the model read «Печки», no named steps
    const WHY = { equipment: [null, 'replace', 'orders'], working: [null, 'bigorder', 'bulk'], expand: [null, 'queue', 'delivery'], tender: [null, 'adv'], gap: [null, 'salary'] };
    for (const co of ['ceh', 'zerno', 'polka']) for (const type of ['equipment', 'working', 'expand', 'tender', 'gap'])
      for (const amount of [800000, 1500000, 3000000, 5000000, 8000000, 12000000, 20000000, 35000000])
        for (const maxPay of [null, 40000, 90000]) for (const deadline of [14, 45, 90]) for (const why of WHY[type])
          for (const v of [{}, { prio: 'speed' }, { client: false }, { noCol: true, noLease: true }, { stmt: true, client: false }, { custom: true }, { ai: true }]) {
            if ((v.prio || v.client === false || v.noCol || v.custom || v.ai) && (deadline !== 45 || why)) continue;   // keep the grid tight
            R.setCo(co); const C = R.COMPANIES[co];
            // custom: a goal in the client's own words the model has read, but named no steps — so no transfer (never a made-up one);
            // ai: the same kind of goal with the language model's answer
            Object.assign(R.G, { type, what: v.ai ? 'Маникюрный стол' : v.custom ? 'Печки' : C.whats[type][0], amount, deadline, maxPay, why, client: v.client ?? true, stmt: !!v.stmt, noCol: !!v.noCol, noLease: !!v.noLease, over: {} });
            Object.assign(R.ST, { prio: v.prio || 'balance', pin: null, gain: null, refused: false, xi: 0, op: null });
            if (v.ai) { R.STATION_TXT[R.goalKey()] = { rows: AI_ROWS, model: 'test' }; R.GOAL_AI[R.goalKey()] = { props: AI_PROPS, model: 'test' }; }
            if (v.custom) R.GOAL_AI[R.goalKey()] = { props: CUSTOM_PROPS, model: 'test' };
            const pl = R.plan(); const tr = Object.fromEntries(R.trace().map(r => [r.op, r.st]));
            const row = { co, type, what: R.G.what, amount, deadline, maxPay, why, client: R.G.client, stmt: R.G.stmt, noCol: R.G.noCol, noLease: R.G.noLease, prio: R.ST.prio,
              ...(v.ai ? { words: AI_ROWS, aiProps: AI_PROPS } : v.custom ? { aiProps: CUSTOM_PROPS } : {}),
              op: pl.op, own: pl.own, mode: pl.mode, partial: !!pl.partial, key: pl.red ? pl.red.key : null, days: pl.red ? pl.red.days : null, P: pl.red ? +pl.red.P.toFixed(6) : null, trace: tr };
            out.push(row);
            // the client's own pick: every live alternative must give the same forced route on both sides
            const alt = Object.entries(pl.cands || {}).find(([o]) => o !== pl.op);
            if (alt && !v.prio) { R.ST.op = alt[0]; const p2 = R.plan(); out.push({ ...row, forceOp: alt[0], op: p2.op, own: p2.own, mode: p2.mode, partial: !!p2.partial, key: p2.red ? p2.red.key : null, days: p2.red ? p2.red.days : null, P: p2.red ? +p2.red.P.toFixed(6) : null, trace: Object.fromEntries(R.trace().map(r => [r.op, r.st])) }); R.ST.op = null; }
          }
    return out;
  });
  fs.writeFileSync(process.argv[3], JSON.stringify(cases));
  console.log('cases', cases.length);
  await b.close();
})();
