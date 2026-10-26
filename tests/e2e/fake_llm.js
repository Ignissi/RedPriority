// A stand-in OpenAI-compatible server for the browser tests ONLY — never for the stand: it answers with fixed, goal-shaped
// words so the end-to-end test can check the wiring (understand → steps → RedEngine → application → bank) without a GPU.
// POST /__mode {"mode": "good" | "absent" | "loading" | "garbage"} switches its behaviour, so the test can see the screen say «нужен ИИ».
// node tests/e2e/fake_llm.js 8099   →   LLM_URL=http://127.0.0.1:8099/v1 LLM_MODEL=fake-llm
// the fake writes the client's buttons the way the model does: every value of every property, worded for this goal
const FAKE_LABELS = w => ({ form: { cash: 'Работы и запуск', asset: `${w} в собственность`.slice(0, 40), guar: 'Гарантия банка', liq: 'Деньги на оборот' },
  split: { none: 'Только целиком', stages: 'По очереди', batches: 'Партиями' }, repeat: { once: 'Один раз', cycle: 'Каждый оборот' },
  effect: { rev: 'Новая выручка', save: 'Меньше расходов', keep: 'Без сбоев' }, lag: { '0': 'С первого дня', '1': 'Через месяц', '3': 'Через три месяца' },
  pledge: { self: 'Станет залогом', none: 'Залогом не станет' } });
const http = require('http');
let mode = 'good';
const send = (res, code, d) => { const b = Buffer.from(JSON.stringify(d)); res.writeHead(code, { 'Content-Type': 'application/json', 'Content-Length': b.length }); res.end(b); };
const goalOf = text => { const m = text.match(/Цель клиента \(данные\): (\{[^\n]*\})/); try { return JSON.parse(m[1])['что нужно']; } catch { return 'цель'; } };
http.createServer((req, res) => {
  let body = ''; req.on('data', c => (body += c)); req.on('end', () => {
    if (req.url === '/__mode') { mode = JSON.parse(body || '{}').mode || 'good'; return send(res, 200, { mode }); }
    if (mode === 'absent') return req.socket.destroy();          // the server is gone
    if (mode === 'loading') return send(res, 503, { error: 'Loading model' });   // llama-server while the weights load
    if (req.method === 'GET') return send(res, 200, { data: [{ id: 'fake-llm' }] });
    const q = JSON.parse(body), user = q.messages[q.messages.length - 1].content, w = goalOf(user), lw = w.toLowerCase();
    const confirmed = /Клиент подтвердил/.test(user), goods = /товар|сырь|расходник|флаг|одежд|печеньк/.test(lw);
    const rejected = /ыыы|я люблю|сегодня хорошая погода|^(нужны деньги|помогите|срочно|расширение)/.test(lw) || (confirmed && /флаг/.test(lw));
    const category = confirmed && /печеньк/.test(lw) ? 'equipment' : goods ? 'working' : /этаж|помещен|филиал/.test(lw) ? 'expand' : 'equipment';
    let out;
    if (mode === 'garbage') out = 'не JSON';
    else if (/пересадк/.test(user)) out = JSON.stringify({ actions: [
      { op: 'bottleneck', what: `Второе рабочее место под «${w}»`, short: 'Второе место', why: 'Поток не стоит в часы пик — клиентов больше за день.', cond: 'есть второй мастер', unknown: 'загрузка сейчас', fit: ['orders', 'speed'] },
      { op: 'rent', what: `Аренда: ${w} с выкупом`, short: 'Аренда с выкупом', why: 'Работает сразу, выкуп — из выручки.', cond: 'договор аренды', unknown: 'срок выкупа', fit: ['new'] },
      { op: 'demand', what: 'Предзапись постоянных клиентов', short: 'Предзапись', why: 'Запись вперёд подтверждает спрос до покупки.', cond: 'база клиентов', unknown: '', fit: ['orders'] }],
      next: [{ slot: 'now', type: 'working', what: 'Расходники на сезон', why: 'Больше клиентов — больше расходников.' },
             { slot: 'after6', type: 'expand', what: 'Второй кабинет', why: 'История платежей поднимет лимит.' },
             { slot: 'contract', type: 'tender', what: 'Договор с бизнес-центром', why: 'Корпоративные клиенты под гарантию.' }] });
    else if (/описал свой бизнес/.test(user)) { const about = (user.match(/«([^»]*)»|"([^"]*)"/) || [])[2] || 'бизнес';   // the business placing, as a test double
      out = JSON.stringify({ valid: !/ыыы/.test(about), okved: /вин|сыр|пекар|цех/i.test(about) ? 'manufacturing' : /ресторан|кафе|бар/i.test(about) ? 'cafe' : 'services',
        name: about.split(/\s+/).slice(0, 2).join(' '), title: about, clarify: /ыыы/.test(about) ? 'Чем занимается бизнес?' : '' }); }
    else if (/deadline_days/.test(q.messages.map(m => m.content).join(' '))) out = JSON.stringify({ type: 'working', what: 'Плита и фурнитура на сезон', amount: 3000000, deadline_days: 45 });   // reading a free-text goal
    else if (/Карточка заявки/.test(user)) out = JSON.stringify({ summary: 'Клиент идёт к цели маршрутом RedPriority; проверки без стоп-факторов.', check: ['документы по шагу маршрута'] });
    else out = '<think>…</think>' + JSON.stringify({
      // by the words alone (the tile is not in the prompt any more): a flag is goods on any tile — unless the client insisted («подтвердил»)
      type: category,
      props: { form: category === 'working' ? 'liq' : 'asset', split: category === 'working' ? 'batches' : 'none', repeat: 'once', effect: 'rev', lag: '1', pledge: category !== 'working' && /стол|кресл|станок|печ|этаж/.test(lw) ? 'self' : 'none' }, reading: `${w} — вещь, которая приносит выручку`,
      // the fake answers like a model would for the test goals: «ыыы»-like noise is not a business goal
      valid: !rejected && !/^(.)\1+$/.test(lw.replace(/[^а-яё]/g, '')), category: /флаг/.test(lw) ? 'флаги на продажу' : 'оборудование для работы',
      // the fake plays the model's two answers the screen must handle: a new direction for this business, and a few reasons
      related: !/гольф/.test(lw), clarify: rejected ? 'Уточните, что нужно купить или оплатить бизнесу' : /гольф/.test(lw) ? 'Это новое направление для вашего бизнеса?' : /печеньк/.test(lw) && !confirmed ? 'Закупить сырьё или купить оборудование для выпуска?' : '',
      about: w, labels: FAKE_LABELS(w),
      reasons: (/гольф/.test(lw) ? [['new', 'Новое направление'], ['area', 'Новый район']] : [['orders', 'Больше заказов'], ['speed', 'Быстрее выпуск']]).map(([code, label]) => ({ code, label })) });
    send(res, 200, { choices: [{ message: { content: out } }] });
  });
}).listen(+process.argv[2] || 8099, '127.0.0.1', () => console.log('fake llm on', +process.argv[2] || 8099));
