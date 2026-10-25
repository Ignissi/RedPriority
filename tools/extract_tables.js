// The engine’s data tables, pulled from the screen exactly as the browser sees them → app/engine/tables.json
// usage: node tools/extract_tables.js frontend/src/app.html app/engine/tables.json
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const grab = (start, endMarker) => { const i = src.indexOf(start); if (i < 0) throw new Error('no ' + start); const j = src.indexOf(endMarker, i); return src.slice(i, j + endMarker.length); };
let code = '';
code += grab('const COMPANIES = {', '\n  };') + '\n';
code += grab('const PROP = [', '\n  ];') + '\n';
code += grab('const CORPUS = `', '`;') + '\n';
code += grab('const STATIONS = {', '\n  };') + '\n';
code += grab('Object.assign(STATIONS.ceh, {', '\n  });') + '\n';
code += grab('STATIONS.polka = {', '\n  };') + '\n';
code += grab('const STATION_TPL = {', '\n  };') + '\n';
code += 'module.exports = { COMPANIES, PROP, CORPUS, STATIONS, STATION_TPL };';
const m = {}; new Function('module', code)(m);
const out = m.exports;
for (const co of Object.values(out.COMPANIES)) delete co.whats;
fs.writeFileSync(process.argv[3], JSON.stringify(out, null, 1));
console.log(Object.keys(out.STATIONS), Object.keys(out.STATIONS.ceh), out.CORPUS.trim().split('\n').length);
