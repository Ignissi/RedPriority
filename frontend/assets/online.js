/* RedPriority · online layer.
   The same screen, now with a server behind it: the trained models for this company (M2 steps, M1 as a formula, M3 effects)
   replace the baked ones, the language model understands the goal and names the candidate steps — words only, RedEngine
   computes every number — the chosen path becomes an application that walks the bank's conveyor, and the bank lens gets the
   live queue with the employee's card. Loaded only by the served build (tools/build_frontend.py); without the API the screen
   keeps working on its own baked numbers and says plainly that the language model is not here. */
(() => {
  'use strict';
  const R = window.__RP;
  if (!R) {
    const s = document.getElementById('coOwnS');
    if (s) s.textContent = 'Не загрузился код страницы. Обновите страницу; подробность ошибки — в консоли браузера.';
    console.error('[RedPriority] Page initialization failed: window.__RP is missing');
    return;
  }

  // ------------------------------------------------------------------ basics
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const mln = v => (v >= 1e6 ? (Math.round(v / 1e5) / 10).toLocaleString('ru-RU') + ' млн ₽' : Math.round(v / 1e3).toLocaleString('ru-RU') + ' тыс. ₽');
  const pct1 = p => (Math.round(p * 1000) / 10).toLocaleString('ru-RU') + '%';
  const hhmm = iso => { const d = new Date(iso); return d.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit', second: '2-digit' }); };
  const store = {
    get: k => { try { return sessionStorage.getItem(k); } catch { return null; } },
    set: (k, v) => { try { v == null ? sessionStorage.removeItem(k) : sessionStorage.setItem(k, v); } catch { /* private mode */ } },
  };
  const define = (o, k, v) => Object.defineProperty(o, k, { value: v, writable: true, configurable: true, enumerable: true });

  const DEMO_INN = { ceh: '7700000007', zerno: '772900000014', polka: '7703000011' };
  const INN_DEMO = Object.fromEntries(Object.entries(DEMO_INN).map(([k, v]) => [v, k]));
  const TEST_INN = [['7700000077', 'ручная проверка'], ['7700000099', 'ЕГРЮЛ: ликвидация'], ['7801234567', 'новый бизнес']];
  const OKV_DEMO = { manufacturing: 'ceh', cafe: 'zerno', retail: 'polka' };
  const OKV_RU = { manufacturing: 'производство', cafe: 'общепит', retail: 'розница', services: 'услуги', construction: 'стройка', transport: 'перевозки' };
  const STEPABLE = new Set(['approved', 'route_offered', 'in_progress', 'manual_review', 'info_requested']);
  const SIGNABLE = new Set([...STEPABLE, 'conditions_confirmed']);
  const FINAL = new Set(['disbursed', 'policy_stop', 'withdrawn']);
  // the client's conveyor line: status → position
  const LINE = ['Подана', 'Проверка полноты', 'Сверка с ЕГРЮЛ, БКИ, ФНС', 'Оценка риска', 'Решение', 'Шаги маршрута', 'Подпись', 'Деньги'];
  const POS = { draft: 0, submitted: 0, completeness: 1, enrichment: 2, scoring: 3, decision: 4, manual_review: 4, info_requested: 4, policy_stop: 4,
                approved: 5, route_offered: 5, in_progress: 5, conditions_confirmed: 6, signing: 6, disbursed: 7, withdrawn: 0 };
  const TRACE_W = { pick: 'красный', ppick: 'красный · этап 1', alt: 'тоже ведёт', part: 'часть цели', fail: 'посчитано', na: 'не про эту цель', skip: 'не понадобилось', on: 'ведёт до конца' };
  const SRC = { completeness: 'Полнота', egrul: 'ЕГРЮЛ', bki: 'БКИ', fns: 'ФНС' };
  const GOAL_W = { equipment: 'Оборудование', working: 'Оборотка', expand: 'Расширение', tender: 'Тендер', gap: 'Кассовый разрыв' };

  const O = window.__RPO = {
    on: false, connection: 'connecting', connectionError: null, model: null, mlInn: null, tok: {}, synthetic: null, lastDemo: 'ceh',
    app: null, sig: null, chain: Promise.resolve(), timer: null, drawer: false,
    staff: null, queue: [], sel: null, card: null, filter: 'all', qTimer: null, info: '',
  };
  try { O.staff = JSON.parse(store.get('rp.staff') || 'null'); } catch { O.staff = null; }

  async function api(path, { method = 'GET', body, tok, timeout = 600000 } = {}) {
    const h = { Accept: 'application/json' };
    if (body) h['Content-Type'] = 'application/json';
    if (tok) h.Authorization = 'Bearer ' + tok;
    const abort = new AbortController(), timer = setTimeout(() => abort.abort(), timeout);
    try {
      const r = await fetch(path, { method, headers: h, cache: 'no-store', signal: abort.signal, body: body ? JSON.stringify(body) : undefined });
      const json = (r.headers.get('content-type') || '').includes('application/json');
      const d = json ? await r.json() : null;
      if (!r.ok || !d) {
        const e = new Error(d && typeof d.detail === 'string' ? d.detail : d && Array.isArray(d.detail) ? d.detail.map(x => x.msg).join('; ') : `${path}: ${!json ? 'сервер вернул страницу вместо данных' : 'HTTP ' + r.status}`);
        e.status = r.status; throw e;
      }
      return d;
    } catch (e) {
      if (e.name === 'AbortError') throw new Error(`${path}: сервер не ответил вовремя`);
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }
  const innNow = () => (O.synthetic ? O.synthetic.inn : DEMO_INN[R.CO.id]);
  async function clientTok(inn) {
    if (!O.tok[inn]) O.tok[inn] = (await api('/api/auth/client', { method: 'POST', body: { inn } })).token;
    return O.tok[inn];
  }
  const appTok = a => O.tok[a.company.inn];

  // ------------------------------------------------------------------ the models for this company: M2 steps · M1 formula · M3 effects
  function rerender() {
    R.syncProps();
    if (R.ST.page === 2 && R.ST.intro) R.renderRoute(false);
    if (R.ST.page === 3) R.renderPlan();
    if (R.ST.page === 4) R.renderNext();
  }
  async function loadModel(inn) {
    if (!O.on || O.mlInn === inn) return;
    O.mlInn = inn; const co = R.CO;
    try {
      const d = await api(`/api/companies/${inn}/model`);
      if (O.mlInn !== inn || R.CO !== co) return;
      co.ml = d; R.applyML(); O.model = d.version; footer(); rerender();
    } catch { O.mlInn = null; }
  }
  // typical goals of this business the stand has the big model's reading for (artifacts/ai_golden.json) — offered under «Что именно»
  async function loadGolden(inn) {
    const dl = $('gWhatList'); if (!dl) return;
    try {
      const d = await api(`/api/ai/golden?inn=${encodeURIComponent(inn)}`);
      if (innNow() !== inn) return;
      dl.innerHTML = (d.goals || []).map(w => `<option value="${esc(w)}"></option>`).join('');
    } catch { dl.innerHTML = ''; }
  }

  // ------------------------------------------------------------------ company: demo switch, client switch, lookup by INN
  function initials(s) { const w = String(s).split(/[^A-Za-zА-Яа-яЁё0-9]+/).filter(Boolean); return ((w[0] || '?')[0] + ((w[1] || '')[0] || '')).toUpperCase(); }
  function companyChanged() { abandon(); loadModel(innNow()); loadGolden(innNow()); aiSoon(); paint(); }
  document.querySelectorAll('#coSw button[data-co]').forEach(b => b.addEventListener('click', () => { O.synthetic = null; O.lastDemo = b.dataset.co; companyChanged(); }));
  document.querySelectorAll('.who button').forEach(b => b.addEventListener('click', () => {
    if (b.dataset.who === 'client' && O.synthetic && !O.synthetic.custom) {   // a found company is not the bank's client: back to the demo business
      O.synthetic = null; R.CO = R.COMPANIES[O.lastDemo]; R.syncGoalForm();
    }
    companyChanged();
  }));
  const innBtn = $('gInnB');
  if (innBtn) innBtn.addEventListener('click', async () => {
    if (!O.on) return;
    const v = $('gInn').value.replace(/\D/g, '');
    if (v.length !== 10 && v.length !== 12) return;
    const box = $('coFound');
    try {
      const c = await api('/api/companies/' + v);
      if (INN_DEMO[v]) { O.synthetic = null; O.lastDemo = INN_DEMO[v]; R.CO = R.COMPANIES[INN_DEMO[v]]; }
      else {
        const base = R.COMPANIES[OKV_DEMO[c.okved_key]] || R.COMPANIES.ceh;
        O.synthetic = { inn: v, ...c };
        R.CO = { ...base, id: v, name: c.name, short: c.short, ini: initials(c.short), okved: c.okved_title, rev: c.revenue_month, months: 0, noFk: false };
      }
      box.innerHTML = `<b>${esc(c.name)}</b><span>${esc(c.okved_title)} · ЕГРЮЛ: ${esc(c.egrul_status.toLowerCase())} ${c.egrul_active ? '✓' : '⚠'} · ${c.age_months} мес. на рынке · ОКВЭД ${esc(c.okved)}</span>`;
      R.syncGoalForm(); companyChanged();
      R.toast(`Нашли по ИНН: ${c.name}`);
    } catch (e) { box.innerHTML = `<b style="color:var(--red)">${esc(e.message)}</b>`; }
  });
  // «Свой бизнес»: the language model places the business in an industry the models know; the server gives it an INN and its
  // own M0–M3; from here it is a company like any other — the same RedEngine on the screen and on the server
  const ownB = $('coOwnB');
  // Claim the served form immediately: a temporary API failure is not a standalone preview.
  if (ownB) ownB.dataset.online = '1';
  if (ownB) ownB.addEventListener('click', async () => {
    const s = $('coOwnS'), about = $('coOwnA').value.trim(), rev = Number(String($('coOwnR').value).replace(/\D/g, ''));
    if (about.length < 3 || !(rev >= 1e5)) { s.textContent = 'Опишите бизнес словами и выручку в месяц — от 100 000 ₽.'; return; }
    s.textContent = 'ИИ читает, чем занимается бизнес…'; ownB.disabled = true;
    try {
      if (!O.on && !await connect()) throw new Error(O.connectionError || 'Сервер пока недоступен. Повторите «Создать».');
      const c = await api('/api/companies/custom', { method: 'POST', body: { about, revenue_month: rev, tenure_months: 12 } });
      const blank = Object.fromEntries(['equipment', 'working', 'expand', 'tender', 'gap'].map(t => [t, ['', 'Цель достигнута', 'бизнес', 0]]));
      O.synthetic = { ...c, custom: true };
      R.useCompany({ ...R.COMPANIES.ceh, ml: null, id: c.inn, custom: true, name: c.name, short: c.short, ini: initials(c.short), okved: c.okved_title, rev: c.revenue_month,
        months: c.tenure_months, noFk: false, whats: blank, def: { type: 'equipment', amount: Math.max(5e5, Math.round(c.revenue_month * 2 / 1e5) * 1e5), deadline: 45, maxPay: null, why: null } });
      $('gInn').value = c.inn;
      s.textContent = `${c.name}: ${c.okved_title}. Модели банка считают его как «${OKV_RU[c.okved_key] || c.okved_key}» · ИНН ${c.inn}. Впишите цель.`;
      companyChanged(); $('gWhat').focus();
    } catch (e) { s.textContent = e.message; }
    finally { ownB.disabled = false; }
  });
  for (const id of ['coOwnA', 'coOwnR']) if ($(id)) $(id).addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); ownB.click(); }
  });
  function testInnChips() {   // the INNs the conveyor scenarios run on, right where a new client types theirs
    const card = $('coNew'); if (!card || $('rpInn')) return;
    const d = document.createElement('div'); d.className = 'rp-inns'; d.id = 'rpInn';
    d.innerHTML = '<span class="fine">Тестовые ИНН:</span>' + TEST_INN.map(([i, t]) => `<button type="button" data-inn="${i}">${i}<small>${esc(t)}</small></button>`).join('');
    card.appendChild(d);
    d.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { $('gInn').value = b.dataset.inn; innBtn.click(); }));
  }

  // ------------------------------------------------------------------ the application: the screen's intent, reconciled with the server
  function sigNow() {
    const m = R.chosen(); if (!m) return null;
    const G = R.G, ST = R.ST;
    return JSON.stringify([innNow(), m.key, ST.xi || 0, ST.op || null, ST.prio, ST.pin || null, !!ST.refused, ST.gain ?? null,
      G.type, G.what, G.amount, G.deadline, G.maxPay || null, !!G.noCol, !!G.noLease, G.why || null, G.over || {}, !!G.client, !!G.stmt, aiUsed(), R.NEWDIR.has(R.goalKey()), R.CONFIRM.has(R.goalKey())]);
  }
  const reconcile = () => (O.chain = O.chain.then(doReconcile).catch(e => { console.warn('[RedPriority]', e.message); paint(); }));
  async function doReconcile() {
    if (!O.on) return;
    const sig = sigNow();
    if (sig && sig !== O.sig && !R.ST.signed) await submitNew(sig);
    const a = O.app;
    if (!a || FINAL.has(a.status) || a.transient) { paint(); return; }
    if (STEPABLE.has(a.status)) {
      for (const s of a.steps) {
        if (s.status === 'pending' && R.ST.done.has(s.step_id)) O.app = await api(`/api/applications/${a.id}/steps/${s.step_id}/complete`, { method: 'POST', tok: appTok(a) });
      }
    }
    if (R.ST.signed && !O.app.presigned && SIGNABLE.has(O.app.status)) O.app = await api(`/api/applications/${a.id}/sign`, { method: 'POST', tok: appTok(a) });
    paint(); poll();
  }
  async function settle(a, ms = 8000) {
    const t0 = Date.now();
    while (a.transient && Date.now() - t0 < ms) { await new Promise(r => setTimeout(r, 300)); a = await api(`/api/applications/${a.id}`, { tok: appTok(a) }); }
    return a;
  }
  async function withdraw(a) {
    try { a = await settle(a); if (!FINAL.has(a.status)) await api(`/api/applications/${a.id}/withdraw`, { method: 'POST', tok: appTok(a) }); } catch { /* it stays in the queue — the bank sees it */ }
  }
  function abandon() { const a = O.app; O.app = null; O.sig = null; clearTimeout(O.timer); if (a && !FINAL.has(a.status)) O.chain = O.chain.then(() => withdraw(a)); paint(); }
  async function submitNew(sig) {
    const inn = innNow(), tok = await clientTok(inn), G = R.G, ST = R.ST, m = R.chosen();
    const old = O.app; O.sig = sig;
    if (old && !FINAL.has(old.status)) await withdraw(old);
    const goal = { type: G.type, what: String(G.what || '').slice(0, 60), amount: Math.round(G.amount), deadline: Math.min(365, Math.max(1, Math.round(G.deadline))),
      maxPay: G.maxPay || null, noCol: !!G.noCol, noLease: !!G.noLease, why: G.why || null, over: G.over || {}, newDir: R.NEWDIR.has(R.goalKey()), confirm: R.CONFIRM.has(R.goalKey()) };
    const a = await api('/api/applications', { method: 'POST', body: { goal }, tok });
    O.app = await api(`/api/applications/${a.id}/submit`, { method: 'POST', tok, body: {
      state: { prio: ST.prio || 'balance', op: ST.op || null, xi: ST.xi || 0, pin: ST.pin || null, refused: !!ST.refused, gain: ST.gain ?? null, ai: aiUsed() },
      route_key: m.key, stmt: !!G.stmt, client: !!G.client } });
    O.screenKey = m.key;
    pill(true); poll();
  }
  function poll() {
    clearTimeout(O.timer);
    const a = O.app; if (!a || FINAL.has(a.status)) return;
    O.timer = setTimeout(async () => {
      const cur = O.app; if (!cur) return;
      try {
        const n = await api(`/api/applications/${cur.id}`, { tok: appTok(cur) });
        if (!O.app || O.app.id !== n.id) return;
        const prev = O.app.status; O.app = n;
        if (prev !== n.status) { said(prev, n); reconcile(); }
        paint();
      } catch { /* the next tick tries again */ }
      poll();
    }, a.transient ? 600 : 1500);
  }
  function said(prev, a) {
    const msg = {
      manual_review: 'Заявку смотрит менеджер банка — шаги можно делать уже сейчас',
      info_requested: 'Банк просит данные — откройте статус заявки',
      route_offered: 'Банк подтвердил маршрут RedPriority — можно идти по шагам',
      approved: 'Условное решение готово — шаги подтверждают условия',
      conditions_confirmed: 'Банк подтвердил все условия — решение готово',
      disbursed: 'Деньги отправлены поставщику',
      policy_stop: 'Маршрут на паузе — подробности в статусе заявки',
    }[a.status];
    if (msg) R.toast(`${a.number}: ${msg}`);
  }

  // ------------------------------------------------------------------ the language model: understands the goal, names the steps
  // Two answers per goal (company · tile · words): the six properties and the tile by meaning; the candidate steps and the next
  // goals. Words only — RedEngine sizes and checks every step. The server keeps the answers, so the application and the bank
  // read the same ones. Not reachable → a goal in the client's own words waits and the screen says why; nothing is replaced behind the client's back.
  O.aiWait = {}; O.switched = {};
  // a goal the model could not answer is not asked again by itself: every render would ask again, and the single model
  // would be busy forever. It is asked again when the client edits the goal, or when the model comes back after «down».
  O.aiFail = {};
  const aiUsed = () => { const k = R.goalKey(); return { goal: !!R.GOAL_AI[k], steps: !!R.STATION_TXT[k] }; };
  const aiBody = () => ({ inn: innNow(), type: R.G.type, what: String(R.G.what || '').slice(0, 60), why: R.G.why || null, confirm: R.CONFIRM.has(R.goalKey()) });
  let aiT; const aiSoon = (ms = 500) => { clearTimeout(aiT); aiT = setTimeout(aiSync, ms); };
  function setAI(state, model) { R.AI.state = state; if (model) R.AI.model = model; aiFooter(); }
  async function aiSync() {
    if (!O.on || !O.llm || O.llm.state === 'off' || R.AI.state === 'loading') return;   // loading: the status loop calls back when it is ready
    const key = R.goalKey(), body = aiBody(), requestKey = key + (body.confirm ? '|confirmed' : '|initial');
    if (!body.what.trim()) return;
    const need = [['goal', R.GOAL_AI], ['steps', R.STATION_TXT]].filter(([t, box]) => !box[key] && !O.aiWait[t + requestKey] && !O.aiFail[t + requestKey]);
    if (!need.length) {   // nothing to ask for this goal: «думает…» left by a goal that changed under a request must not stay on
      if (R.AI.state === 'wait' && !Object.keys(O.aiWait).length) setAI(O.aiFail['goal' + requestKey] || O.aiFail['steps' + requestKey] ? 'error' : 'ok');
      return;
    }
    setAI('wait'); rerender();
    let fail = null;
    await Promise.all(need.map(async ([task]) => {
      O.aiWait[task + requestKey] = true;
      try {
        const d = await api('/api/ai/' + task, { method: 'POST', body });
        if (!!body.confirm !== R.CONFIRM.has(key)) return;   // an older interpretation cannot overwrite «оставить»
        if (d.state !== 'ok') { fail = d; O.aiFail[task + requestKey] = d.state === 'error' ? 'error' : 'down'; return; }
        if (task === 'goal') R.GOAL_AI[key] = { props: d.props, type_hint: d.type_hint, reading: d.reading, model: d.model, valid: d.valid !== false, related: d.related !== false, reasons: d.reasons || [], labels: d.labels || null, reason_labels: d.reason_labels || {}, fits: d.fits !== false, category: d.category || '', clarify: d.clarify || '', confirmed: !!d.confirmed };
        else { R.STATION_TXT[key] = { rows: d.rows, model: d.model }; R.NEXT_AI[key] = { rows: d.next || [], model: d.model }; }
        R.AI.model = d.model;
        if (task === 'goal' && key === R.goalKey()) rerender();   // show the reading without waiting for the step wording
      } catch (e) { fail = { state: 'down', reason: e.message }; O.aiFail[task + requestKey] = 'down'; }
      finally { delete O.aiWait[task + requestKey]; }
    }));
    if (key !== R.goalKey() || !!body.confirm !== R.CONFIRM.has(key)) { if (!Object.keys(O.aiWait).length) aiSoon(0); return; }   // the goal changed meanwhile: the indicator follows the current goal, never stays «думает…»
    setAI(fail ? (fail.state === 'error' ? 'error' : 'down') : 'ok');
    if (!fail) {
      const g = R.GOAL_AI[key], n = (R.STATION_TXT[key] && R.STATION_TXT[key].rows.length) || 0;
      if (g && maybeSwitchType(g)) return;
      if (g && g.valid === false) R.toast(`ИИ не понял «${R.G.what}» как цель бизнеса — уточните, что покупаете и для чего`);
      else if (R.ST.page === 2 && R.ST.intro) R.toast(`ИИ прочитал «${R.G.what}»${n ? ` и назвал ${n} ${n === 1 ? 'шаг' : n < 5 ? 'шага' : 'шагов'}` : ''} — RedEngine пересчитал маршрут`);
    }
    rerender();
  }
  // the tile the client did not choose himself follows the model's reading — once per goal, out loud
  function maybeSwitchType(g) {
    const G = R.G, w = R.CO.id + '|' + String(G.what || '').trim().toLowerCase();
    if (g.valid === false || !g.type_hint || g.type_hint === G.type || (G.touched && G.touched.type) || O.switched[w] || !R.customWhat()) return false;
    O.switched[w] = true;
    Object.assign(G, { type: g.type_hint, why: null, over: {} });
    R.syncGoalForm(); rerender();
    R.toast(`ИИ понял «${G.what}» как «${GOAL_W[g.type_hint]}» — плитку можно вернуть`);
    aiSoon(0);
    return true;
  }
  function aiFooter() {
    const f = $('rpAi'); if (!f) return;
    const st = R.AI.state, m = R.AI.model || (O.llm && O.llm.model) || '';
    f.className = 'rp-ai ' + st;
    f.innerHTML = `<i></i>ИИ${m ? ' · ' + esc(m) : ''} · ${{ ok: 'на связи', wait: 'думает…', loading: 'загружается…', down: 'недоступен', error: 'ответ не прошёл проверку', none: 'не подключён на стенде', off: 'нет' }[st] || st}`;
  }
  let aiStatusTimer;
  async function aiStatusLoop() {
    clearTimeout(aiStatusTimer);
    if (!O.on) { connect(); return; }
    try {
      const s = await api('/api/ai/status', { timeout: 8000 }); O.llm = s;
      if (R.AI.state !== 'wait') {
        const was = R.AI.state;
        setAI(s.state === 'off' ? 'none' : s.state === 'ok' ? (was === 'error' ? 'error' : 'ok') : s.state === 'loading' ? 'loading' : 'down', s.model);
        if (s.state === 'ok' && was !== 'ok') { for (const k of Object.keys(O.aiFail)) if (O.aiFail[k] === 'down') delete O.aiFail[k]; aiSoon(0); rerender(); }
        if (s.state !== 'ok' && was === 'ok') rerender();
      }
    } catch (e) {
      connectionLost(e); connect(); return;
    }
    aiStatusTimer = setTimeout(aiStatusLoop, R.AI.state === 'ok' ? 15000 : 5000);
  }

  // wrap the screen's own actions: they do exactly what they did, the server follows
  R.wrap('choosePath', (orig, ...a) => { orig(...a); reconcile(); });
  R.wrap('markDone', (orig, ...a) => { orig(...a); reconcile(); });
  R.wrap('sign', (orig, ...a) => { orig(...a); reconcile(); });
  R.wrap('renderPlan', (orig, ...a) => { orig(...a); tagSteps(); if (O.app && sigNow() && sigNow() !== O.sig && !R.ST.signed) reconcile(); });
  R.wrap('renderBank', (orig, ...a) => { orig(...a); bank(); });
  R.wrap('go', (orig, ...a) => { if (a[0] === 2) aiSoon(0); orig(...a); if (R.ST.page !== 'B') clearTimeout(O.qTimer); });
  R.wrap('renderRoute', (orig, ...a) => { orig(...a); aiSoon(300); });
  R.wrap('switchType', (orig, ...a) => { orig(...a); aiSoon(0); });
  R.wrap('confirmTile', (orig, ...a) => { orig(...a); O.aiFail = {}; aiSoon(0); });   // «оставить»: ask the model again, now under the confirmed tile
  // while the client is still typing the goal, the model is already reading it; a tile or a reason chip — the same
  document.addEventListener('input', e => { if (e.target && (e.target.id === 'gWhat' || e.target.id === 'pWhat')) { O.aiFail = {}; aiSoon(800); } });
  document.addEventListener('click', e => { if (e.target.closest && e.target.closest('.gtile, .ng')) aiSoon(300); });

  // ------------------------------------------------------------------ client: status pill, drawer, step tags
  function pill(flash) {
    let b = $('rpSt');
    const navr = document.querySelector('.navr');
    if (!b && navr) {
      b = document.createElement('button'); b.type = 'button'; b.id = 'rpSt'; b.className = 'rpst';
      b.setAttribute('aria-expanded', 'false'); b.setAttribute('aria-controls', 'rpDr');
      b.addEventListener('click', () => { O.drawer = !O.drawer; paint(); });
      navr.insertBefore(b, navr.firstChild);
    }
    if (!b) return;
    const a = O.app;
    b.hidden = !a;
    if (!a) return;
    b.className = 'rpst ' + (a.transient ? 'busy' : a.status === 'info_requested' ? 'ask' : a.status === 'disbursed' ? 'done' : FINAL.has(a.status) ? 'idle' : 'live');
    b.innerHTML = `<i></i><span class="n">${esc(a.number)}</span><span class="t">${esc(a.status_title)}</span>`;
    b.setAttribute('aria-expanded', String(O.drawer));
    b.title = 'Статус заявки в банке';
    if (flash) { b.classList.remove('flash'); void b.offsetWidth; b.classList.add('flash'); }
  }
  function drawer() {
    let d = $('rpDr');
    if (!d) {
      d = document.createElement('aside'); d.id = 'rpDr'; d.className = 'rpdr'; d.setAttribute('aria-label', 'Статус заявки');
      document.body.appendChild(d);
      d.addEventListener('click', async e => {
        const t = e.target.closest('[data-act]'); if (!t) return;
        if (t.dataset.act === 'close') { O.drawer = false; paint(); }
        if (t.dataset.act === 'info') {
          const a = O.app, txt = ($('rpInfo') || {}).value || '';
          try { O.app = await api(`/api/applications/${a.id}/info`, { method: 'POST', tok: appTok(a), body: { text: txt } }); O.info = ''; R.toast('Данные отправлены — банк пересчитывает риск'); poll(); } catch (er) { R.toast(er.message); }
          paint();
        }
      });
      d.addEventListener('input', e => { if (e.target.id === 'rpInfo') O.info = e.target.value; });
    }
    const a = O.app;
    d.hidden = !(a && O.drawer);
    if (d.hidden) { O.drKey = null; return; }
    const key = JSON.stringify([a.id, a.status, a.version, a.events.length, a.steps.map(s => s.status), a.checks.length, O.model]);
    if (key === O.drKey) return;            // nothing new: keep the text the client is typing
    O.drKey = key;
    const pos = POS[a.status] ?? 0, paused = a.status === 'policy_stop', ask = a.status === 'info_requested', mgr = a.status === 'manual_review';
    const line = LINE.map((t, i) => `<li class="${i < pos || a.status === 'disbursed' ? 'ok' : i === pos ? (paused ? 'pause' : 'now') : ''}" title="${esc(t)}"><i></i></li>`).join('');
    const stage = a.status === 'disbursed' ? 'Готово · деньги отправлены' : `Этап ${pos + 1} из ${LINE.length} · ${paused ? 'пауза' : mgr ? 'решение у менеджера' : ask ? 'ждём данные' : LINE[pos].toLowerCase()}`;
    const same = O.screenKey && a.route_key === O.screenKey;
    const steps = a.steps.map(s => `<li class="${s.status}"><b>${esc(s.title)}</b><span>${s.status === 'verified' ? 'подтверждено' : s.status === 'submitted' ? 'документы у банка' : 'впереди'}</span></li>`).join('');
    const checks = a.checks.filter(c => c.source !== 'completeness').map(c => `<li class="${c.result}"><b>${SRC[c.source] || c.source}</b><span>${esc(c.summary)}</span></li>`).join('');
    const ev = a.events.slice().reverse().slice(0, 7).map(e => `<li><time>${hhmm(e.ts)}</time><span>${esc(e.message)}</span></li>`).join('');
    d.innerHTML = `
      <div class="rpdr-h"><div><span class="label">Заявка ${esc(a.number)}</span><b>${esc(a.status_title)}</b></div><button type="button" class="rpdr-x" data-act="close" aria-label="Закрыть">×</button></div>
      <div><ol class="rpdr-line">${line}</ol><span class="rpdr-stage">${esc(stage)}</span></div>
      ${ask ? `<div class="rpdr-ask"><b>Банк просит</b><p>${esc(a.request_note || 'документы')}</p><textarea id="rpInfo" class="inp" rows="2" placeholder="Например: справка ФНС об уплате приложена">${esc(O.info)}</textarea><button type="button" class="btn primary" data-act="info">Отправить</button></div>` : ''}
      ${paused ? `<div class="rpdr-ask pause"><b>Маршрут на паузе</b><p>${esc((a.events.filter(e => e.to === 'policy_stop').pop() || {}).message || '')}</p></div>` : ''}
      ${mgr ? '<p class="rpdr-note">Менеджер банка смотрит заявку. Шаги маршрута можно делать уже сейчас — они не пропадут.</p>' : ''}
      ${a.steps.length ? `<span class="label">Шаги у банка</span><ul class="rpdr-steps">${steps}</ul>` : ''}
      ${checks ? `<span class="label">Проверки</span><ul class="rpdr-checks">${checks}</ul>` : ''}
      <span class="label">История</span><ul class="rpdr-ev">${ev}</ul>
      <p class="fine">${same ? 'Путь сверен: RedEngine на сервере построил тот же маршрут ✓' : a.route_key ? 'Путь зафиксирован сервером' : ''}${O.model ? ' · модель ' + esc(O.model) : ''}</p>`;
  }
  function tagSteps() {
    const a = O.app, m = R.chosen(); if (!a || !m) return;
    const by = Object.fromEntries(a.steps.map(s => [s.step_id, s.status]));
    document.querySelectorAll('#slist > li').forEach((li, i) => {
      const st = m.steps[i]; if (!st || !R.ST.done.has(st.id)) return;
      const p = li.querySelector('.spill2'); if (!p) return;
      if (by[st.id] === 'submitted') { p.textContent = 'У банка'; p.classList.add('rp-wait'); }
      else if (by[st.id] === 'verified') { p.textContent = 'Подтверждено'; p.classList.remove('rp-wait'); }
    });
  }
  function footer() {
    const f = document.querySelector('footer .wrap span:last-child'); if (!f) return;
    if (!f.dataset.base) f.dataset.base = f.textContent;
    f.innerHTML = `${esc(f.dataset.base)} · <span class="rp-on"><i></i>${O.on ? 'сервер подключён' : 'переподключение к серверу'}${O.model ? ' · модели ' + esc(O.model) : ''}</span> · <span id="rpAi" class="rp-ai"></span> · <a href="docs" target="_blank" rel="noopener">API</a>`;
    aiFooter();
  }
  function paint() { pill(); drawer(); if (R.ST.page === 3) tagSteps(); }
  O.paint = paint;

  // ------------------------------------------------------------------ bank: the live conveyor
  const ST_CLS = s => (s === 'manual_review' || s === 'info_requested' ? 'warn' : s === 'policy_stop' || s === 'withdrawn' ? 'off' : s === 'disbursed' ? 'done' : 'live');
  const FILTERS = [
    ['all', 'Все', () => true],
    ['mgr', 'Ждут банк', a => a.status === 'manual_review' || a.waiting_review > 0],
    ['route', 'На маршруте', a => ['approved', 'route_offered', 'in_progress', 'conditions_confirmed', 'signing', 'info_requested'].includes(a.status)],
    ['done', 'Выдано', a => a.status === 'disbursed'],
    ['off', 'Пауза и отзыв', a => a.status === 'policy_stop' || a.status === 'withdrawn'],
  ];
  function bank() {
    const wrap = document.querySelector('#pB .wrap'); if (!wrap) return;
    let box = $('rpq');
    if (!box) {
      box = document.createElement('div'); box.id = 'rpq'; box.className = 'card rpq';
      const head = wrap.querySelector('.pb-head');
      head ? head.after(box) : wrap.prepend(box);
      box.addEventListener('click', onBankClick);
      box.addEventListener('submit', onLogin);
    }
    if (!O.on) { box.innerHTML = '<h3>Конвейер заявок</h3><p class="fine">Сервер не подключён — запустите стенд (docker compose up), и здесь появится живая очередь.</p>'; return; }
    if (!O.staff) {
      box.innerHTML = `<div class="rpq-h"><div><h3>Конвейер заявок <span class="rp-on"><i></i>онлайн</span></h3><p class="fine">Вход сотрудника банка</p></div></div>
        <form class="rpq-login" autocomplete="off"><label><span class="label">Логин</span><input class="inp" name="login" value="manager"></label>
        <label><span class="label">Пароль</span><input class="inp" name="password" type="password" value="demo123"></label>
        <button type="submit" class="btn primary">Войти</button><p class="fine">Тестовые учётки: manager / demo123 — менеджер · risk / demo123 — андеррайтер</p></form>`;
      return;
    }
    loadQueue();
  }
  async function onLogin(e) {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      const d = await api('/api/auth/login', { method: 'POST', body: { login: f.get('login'), password: f.get('password') } });
      O.staff = { token: d.token, user: d.user }; store.set('rp.staff', JSON.stringify(O.staff)); O.qKey = null; bank();
    } catch (er) { R.toast(er.message); }
  }
  async function loadQueue() {
    clearTimeout(O.qTimer);
    if (R.ST.page !== 'B' || !O.staff) return;
    try {
      O.queue = await api('/api/bank/applications', { tok: O.staff.token });
      if (O.sel) O.card = await api(`/api/bank/applications/${O.sel}`, { tok: O.staff.token });
    } catch (e) {
      if (e.status === 401 || e.status === 403) { O.staff = null; store.set('rp.staff', null); bank(); return; }
    }
    renderQueue();
    O.qTimer = setTimeout(loadQueue, 2000);
  }
  function renderQueue(force) {
    const box = $('rpq'); if (!box || !O.staff) return;
    const key = JSON.stringify([O.filter, O.sel, O.queue.map(a => [a.id, a.version, a.status, a.steps_done, a.waiting_review, a.assignee]), O.card && [O.card.id, O.card.version, O.card.events.length, O.card.steps.map(s => s.status)]]);
    if (!force && key === O.qKey && box.querySelector('.rpq-g')) return;
    O.qKey = key;
    const focused = document.activeElement && document.activeElement.id === 'rpqC';
    const keep = ($('rpqC') || {}).value;
    const f = FILTERS.find(x => x[0] === O.filter) || FILTERS[0];
    const rows = O.queue.filter(f[2]);
    const u = O.staff.user;
    box.innerHTML = `
      <div class="rpq-h"><div><h3>Конвейер заявок <span class="rp-on"><i></i>онлайн</span></h3>
        <p class="fine">Заявки из кабинета · проверки ЕГРЮЛ, БКИ, ФНС · скоринг · решение · шаги маршрута</p></div>
        <div class="rpq-u"><span>${esc(u.name)} · ${u.role === 'underwriter' ? 'андеррайтер' : 'менеджер'}</span><button type="button" class="btn sm" data-q="out">Выйти</button></div></div>
      <div class="rpq-f" role="group" aria-label="Фильтр">${FILTERS.map(([k, t, fn]) => `<button type="button" data-f="${k}" aria-pressed="${k === O.filter}">${t}<b>${O.queue.filter(fn).length}</b></button>`).join('')}</div>
      <div class="rpq-g">
        <div class="tscroll"><table class="ctab rpq-t"><thead><tr><th>Заявка</th><th>Компания и цель</th><th>PD</th><th>Шаги</th></tr></thead><tbody>
        ${rows.map(a => `<tr data-id="${a.id}" class="${a.id === O.sel ? 'sel' : ''}" tabindex="0">
          <td class="m">${esc(a.number)}<small><span class="rpq-s ${ST_CLS(a.status)}">${esc(a.status_title)}</span></small></td>
          <td><b>${esc(a.company)}</b><small>${esc(a.goal.what || GOAL_W[a.goal.type])} · ${mln(a.goal.amount)}${a.red_op ? ' · ' + esc(R.OPS[a.red_op] || a.red_op) : ''}</small></td>
          <td class="m">${a.pd != null ? pct1(a.pd) : '—'}</td>
          <td class="m">${a.steps ? `${a.steps_done}/${a.steps}` : '—'}${a.waiting_review ? `<small class="warn">${a.waiting_review} ждут</small>` : ''}</td></tr>`).join('') || '<tr><td colspan="4" class="fine">Пусто</td></tr>'}
        </tbody></table></div>
        <div class="rpq-d">${card()}</div>
      </div>`;
    const c = $('rpqC'); if (c && keep) { c.value = keep; if (focused) { c.focus(); c.setSelectionRange(keep.length, keep.length); } }
  }
  function card() {
    const a = O.card;
    if (!a) return '<p class="fine rpq-empty">Выберите заявку — здесь проверки, скоринг с объяснением, решение RedEngine и действия.</p>';
    const d = a.decision || {}, sc = a.scoring || {}, red = d.red || {};
    const tr = d.trace || {};
    const moves = Object.keys(R.OPS).map(k => `<li class="${(tr[k] || '').replace(/\W/g, '')} ${k === d.op ? 'op' : ''}"><b>${esc(R.OPS[k])}</b><span>${esc(TRACE_W[tr[k]] || '—')}</span></li>`).join('');
    // SHAP of M0: red raises the risk, grey lowers it; the arrow says the same, the number is the contribution in log-odds
    const shap = (sc.shap_pd || []).map(s => { const w = Math.min(100, Math.abs(s.contribution) * 90), up = s.contribution > 0; return `<li><span>${esc(s.name)}<small>${esc(s.value)}</small></span><i class="${up ? 'up' : 'down'}" style="--w:${w.toFixed(0)}%"></i><em class="${up ? 'up' : 'down'}">${up ? '↑ +' : '↓ −'}${Math.abs(s.contribution).toFixed(2).replace('.', ',')}</em></li>`; }).join('');
    const checks = (a.checks || []).map(c => `<li class="${c.result}"><b>${SRC[c.source] || c.source}</b><span>${esc(c.summary)}</span></li>`).join('');
    const steps = (a.steps || []).map(s => `<li class="${s.status}"><b>${esc(s.title)}</b><span>${s.status === 'verified' ? 'подтверждено' + (s.verified_by ? ' · ' + esc(s.verified_by) : '') : s.status === 'submitted' ? 'документы на проверке' : 'клиент ещё не дошёл'}${s.p != null ? ` · шанс ${Math.round(s.p * 100)}%` : ''}</span>${s.status === 'submitted' ? `<button type="button" class="btn sm" data-verify="${esc(s.step_id)}">Подтвердить</button>` : ''}</li>`).join('');
    const ev = (a.events || []).slice().reverse().slice(0, 12).map(e => `<li><time>${hhmm(e.ts)}</time><span><b>${esc(e.actor)}</b> ${esc(e.message || '')}</span></li>`).join('');
    const mr = a.status === 'manual_review';
    const route = (red.all || []).map(id => esc(R.stepName(id))).join(' → ');
    return `
      <div class="rpq-dh"><div><span class="label">${esc(a.number)} · v${a.version}</span><b>${esc(a.company.name)}</b>
        <span class="fine">ИНН ${esc(a.company.inn)} · ${esc(a.company.okved_title)} · ${a.company.is_client ? 'клиент банка' : 'новый клиент'}${a.assignee ? ' · ведёт ' + esc(a.assignee) : ''}</span></div>
        <span class="rpq-s ${ST_CLS(a.status)}">${esc(a.status_title)}</span></div>
      <p class="rpq-goal"><b>${esc(a.goal.what || GOAL_W[a.goal.type])}</b> · ${mln(a.goal.amount)} · через ${a.goal.deadline} дн.${a.goal.maxPay ? ' · платёж до ' + Math.round(a.goal.maxPay / 1000) + ' тыс./мес' : ''}${a.presigned ? ' · <span class="warn">подписано заранее</span>' : ''}</p>
      <section><span class="label">RedEngine · путь RedPriority</span>
        <p class="rpq-route">${route || '—'}${red.days ? ` · ${red.days} дн. · шанс пройти ${d.partial ? 'путь к этапу 1' : 'весь путь'} ${Math.round((red.P || 0) * 100)}%` : d.partial ? ' · этап 1' : ''}</p>
        ${red.P != null ? `<p class="rpq-say"><b>${Math.round(red.P * 100)}% — это шанс на старте:</b> что клиент пройдёт все шаги, считая от первого. Когда шаги пройдены, банк одобряет ${d.partial ? 'этап 1' : 'всю сумму'} — у клиента на лестнице это 100%.</p>` : ''}
        <ol class="rpq-moves">${moves}</ol></section>
      ${aiCard(d)}
      <section><span class="label">Проверки</span><ul class="rpq-checks">${checks || '<li class="fine">идут…</li>'}</ul></section>
      ${sc.pd != null ? `<section><span class="label">Скоринг · CatBoost с монотонными ограничениями</span>
        <div class="rpq-kpi"><div><b class="${a.pd > 0.12 ? 'warn' : ''}">${pct1(sc.pd)}</b><span>PD — риск невозврата за 12 мес. · класс ${esc(sc.pd_band)}</span></div>
        <div><b>±${(sc.pd_spread * 100).toFixed(1).replace('.', ',')} п.п.</b><span>насколько расходятся 5 моделей</span></div>
        <div><b>${Math.round(sc.approval * 100)}%</b><span>шанс одобрения сразу, одной заявкой</span></div></div>
        <div class="rpq-shh"><b>Почему такой риск</b><span>SHAP · вклад в PD</span></div>
        <p class="rpq-lg"><span><i class="up"></i>красное — повышает риск</span><span><i class="down"></i>серое — снижает</span><span>чем длиннее полоска, тем сильнее</span></p>
        <ul class="rpq-shap">${shap}</ul></section>` : ''}
      <section><span class="label">Шаги маршрута</span><ul class="rpq-steps">${steps || '<li class="fine">появятся после решения</li>'}</ul></section>
      <section class="rpq-act">
        <button type="button" class="btn sm" data-a="take" ${a.assignee ? 'disabled' : ''}>Взять в работу</button>
        <button type="button" class="btn sm primary" data-a="approve" ${mr ? '' : 'disabled'}>Одобрить путь</button>
        <input class="inp" id="rpqC" placeholder="Что запросить у клиента" ${mr ? '' : 'disabled'}>
        <button type="button" class="btn sm" data-a="request_info" ${mr ? '' : 'disabled'}>Запросить данные</button>
        <button type="button" class="btn sm" data-a="stop" ${mr ? '' : 'disabled'}>Остановить</button>
      </section>
      <section><span class="label">История · версия ${a.version}</span><ul class="rpq-ev">${ev}</ul></section>`;
  }
  function aiCard(d) {   // the language model's words on the bank's card — with their source, or plainly «нет»
    const ai = d.ai || {}, sm = ai.summary, used = ai.words === 'ai' ? 'шаги назвал ИИ' : ai.words === 'demo' ? 'шаги — сохранённый ответ демо' : 'шагов от ИИ нет';
    const head = `<span class="label">ИИ · коротко для менеджера</span>`;
    const src = `<p class="fine">${used}${ai.goal ? ' · цель понял ИИ' : ''}${(ai.steps || ai.goal) ? ' · ' + esc((ai.steps || ai.goal).model || '') : ''} · числа — RedEngine и модели</p>`;
    if (!sm) return `<section>${head}<p class="fine">пишет…</p>${src}</section>`;
    if (sm.state !== 'ok') return `<section>${head}<p class="fine">${sm.state === 'off' ? 'Языковая модель на стенде не подключена — сводки нет.' : 'Языковая модель недоступна — сводки нет.'}</p>${src}</section>`;
    return `<section>${head}<p class="rpq-ai">${esc(sm.summary)}</p>${(sm.check || []).length ? `<ul class="rpq-aichk">${sm.check.map(c => `<li>${esc(c)}</li>`).join('')}</ul>` : ''}${src}</section>`;
  }
  async function onBankClick(e) {
    const t = e.target;
    const tok = O.staff && O.staff.token;
    const q = t.closest('[data-q]'), f = t.closest('[data-f]'), row = t.closest('tr[data-id]'), act = t.closest('[data-a]'), ver = t.closest('[data-verify]');
    try {
      if (q && q.dataset.q === 'out') { O.staff = null; store.set('rp.staff', null); O.sel = null; O.card = null; bank(); return; }
      if (f) { O.filter = f.dataset.f; renderQueue(true); return; }
      if (row) {
        O.sel = +row.dataset.id; O.card = await api(`/api/bank/applications/${O.sel}`, { tok }); renderQueue(true);
        if (innerWidth <= 980) document.querySelector('#rpq .rpq-d').scrollIntoView({ behavior: 'smooth', block: 'start' });
        return;
      }
      if (act && !act.disabled) {
        O.card = await api(`/api/bank/applications/${O.sel}/actions`, { method: 'POST', tok, body: { action: act.dataset.a, comment: ($('rpqC') || {}).value || '', version: O.card.version } });
        R.toast({ take: 'Заявка у вас в работе', approve: 'Путь RedPriority одобрен — клиент видит это сразу', request_info: 'Запрос ушёл клиенту', stop: 'Остановлено по политике' }[act.dataset.a]);
        loadQueue(); return;
      }
      if (ver) { O.card = await api(`/api/bank/applications/${O.sel}/steps/${ver.dataset.verify}/verify`, { method: 'POST', tok }); R.toast('Документы подтверждены'); loadQueue(); }
    } catch (er) {
      R.toast(er.status === 409 ? er.message : 'Не получилось: ' + er.message);
      if (er.status === 409) loadQueue();
    }
  }
  document.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.matches && e.target.matches('#rpq tr[data-id]')) e.target.click(); });

  // ------------------------------------------------------------------ start: the API is there or it is not
  let connectionPromise = null, reconnectTimer;
  function connectionLost(e) {
    O.on = false; O.connection = 'retrying'; O.connectionError = e.message;
    setAI('down'); footer();
    const s = $('coOwnS');
    if (s && !ownB.disabled) {
      s.dataset.connectionError = '1';
      s.textContent = `Подключение к серверу восстанавливается: ${e.message}. Поля можно заполнить; «Создать» повторит подключение.`;
    }
    console.warn('[RedPriority] Connection:', e.message);
  }
  function connect() {
    if (O.on) return Promise.resolve(true);
    if (connectionPromise) return connectionPromise;
    clearTimeout(reconnectTimer);
    connectionPromise = (async () => {
    try {
      const h = await api('/health', { timeout: 8000 });
      if (h.status !== 'ok' || !h.llm) throw new Error('/health: ответ не от сервера RedPriority');
      O.on = true; O.model = h.model_version; O.llm = h.llm || { state: 'off' };
      O.connection = 'online'; O.connectionError = null;
      R.AI.state = O.llm.state === 'off' ? 'none' : O.llm.state === 'ok' ? 'ok' : O.llm.state === 'loading' ? 'loading' : 'down'; R.AI.model = O.llm.model;
      footer(); testInnChips();
      if ($('coOwnS') && $('coOwnS').dataset.connectionError) {
        delete $('coOwnS').dataset.connectionError;
        $('coOwnS').textContent = 'Сервер подключён. Нажмите «Создать» — ИИ прочитает ваш бизнес.';
      }
      for (const k of Object.keys(O.aiFail)) if (O.aiFail[k] === 'down') delete O.aiFail[k];
      loadModel(innNow()); loadGolden(innNow());
      aiSoon(0); clearTimeout(aiStatusTimer); aiStatusTimer = setTimeout(aiStatusLoop, 15000);
      if (R.ST.page === 'B') bank();
      return true;
    } catch (e) {
      connectionLost(e);
      if (location.protocol !== 'file:') reconnectTimer = setTimeout(connect, 3000);
      return false;
    } finally { connectionPromise = null; }
    })();
    return connectionPromise;
  }
  O.reconnect = connect;
  window.addEventListener('online', () => { if (!O.on) connect(); });
  document.addEventListener('rp:connect', () => connect());
  connect();
})();
