// Optional, read-only comparison. No keys or positions are sent to the feeds.
(() => {
  'use strict';
const daysOff=new Set(('2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 2026-09-07 2026-11-26 2026-12-25 '+
 '2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24 '+
 '2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04 2028-09-04 2028-11-23 2028-12-25').split(' '))
const shortDays=new Set(['2026-11-27','2026-12-24','2027-11-26','2028-07-03','2028-11-24'])
const nyTime=new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York',year:'numeric',month:'2-digit',day:'2-digit',hourCycle:'h23',hour:'2-digit',minute:'2-digit'})
function sessionAt(t){
 const a=Object.fromEntries(nyTime.formatToParts(t).map(({type,value})=>[type,value]))
 const day=a.year+'-'+a.month+'-'+a.day, m=60*a.hour+Number(a.minute),half=shortDays.has(day)
 const close=half?780:960, end=half?1020:1200
 const off=(a.year<'2026'||a.year>'2028')||[0,6].includes(new Date(day).getUTCDay())||daysOff.has(day)||m<240||m>=end
 const name=off?'Outside reader hours':m<570?'Premarket':m<close?'Regular session':'After-hours'
 return {day,m,name,close,off,regular:name==='Regular session',key:day+name}
}

function timely(q,symbol,now=Date.now()){
  if(!q || q.symbol!==symbol || !Number.isFinite(q.as_of) ||
    !(Number.isFinite(q.price)&&q.price>0) || q.currency && q.currency!=='USD')return false;
  const t=q.as_of*1000,ss=sessionAt(now);
  return !ss.off && t<=now && now-t<=(ss.regular?90000:180000) && sessionAt(t).key===ss.key;
}

// Research model v1. Units are score points, never probabilities.
// Gamma modulates the last move. It is not a standalone direction signal.
function adjustment(imbalance, move) {
  if (![imbalance,move].every(Number.isFinite) || Math.abs(imbalance)>1 || move<=-1) return null;
  return -0.18 * imbalance * Math.tanh(move / 0.01);
}
function candidate(score, imbalance, move) {
  const delta=adjustment(imbalance,move);
  if (!Number.isFinite(score)||delta===null) return null;
  const value=Math.min(1,Math.max(-1,score+delta));
  return {baseline:score,value,delta:value-score,side:Math.abs(value)<.12?0:Math.sign(value)};
}
function rankScore(points, imbalance, move) {
  const delta=adjustment(imbalance,move);
  if (delta===null || !Number.isFinite(points)) return null;
  return Math.min(20,Math.max(0,points+10*delta));
}
function pressure(strikes) {
  if (!Array.isArray(strikes) || strikes.length<3) return null;
  let gross=0, net=0;
  const seen=new Set();
  for (const b of strikes) {
    if (!Number.isFinite(b?.g)||!Number.isFinite(b?.k)||b.k<=0||seen.has(b.k)) return null;
    gross+=Math.abs(b.g); net+=b.g; seen.add(b.k);
  }
  return gross>0 && Number.isFinite(gross) ? net/gross : null;
}

  const root = 'https://samin110597-create.github.io/stock-truth-v2/';
  const valid = n => Number.isFinite(n) && n > 0;
  const symbolOK = s => /^[A-Z]{1,6}$/.test(s);
  const money = v => valid(v) ? '$' + v.toFixed(2) : '—';
  const stamp = t => new Date(t).toLocaleString('en-US', {
    timeZone: 'America/New_York', month:'short', day:'numeric', year:'numeric',
    hour:'numeric', minute:'2-digit', second:'2-digit'
  }) + ' ET';
  const iso = s => typeof s === 'string' && /^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$/.test(s) ? Date.parse(s) : NaN;

  function normalizeQuote(q, symbol, now) {
    if (!q || q.symbol !== symbol || (q.currency && q.currency !== 'USD') ||
        (q.source_symbol && q.source_symbol !== symbol) ||
        ['DISAGREE','WARN'].includes(q.cross_validation?.status) ||
        !valid(q.price) || !valid(q.as_of) || typeof q.provider !== 'string') return null;
    const t = q.as_of * 1000;
    if (t > now || now-t > 7*86400000) return null;
    return {price:q.price, t, source:q.provider, old:!timely(q,symbol,now)||q.provider.startsWith('Saved Q-State')};
  }

  function normalizeMap(g, symbol, now) {
    const t = iso(g?.updated);
    if (g?.ticker !== symbol || g.proxy || !valid(g.spot) || !Number.isFinite(g.totalGex) ||
        !(t>0 && t<=now) || now-t>7*86400000 || !Array.isArray(g.strikes) ||
        !g.strikes.some(b => valid(b?.k) && Number.isFinite(b.g) && b.g!==0)) return null;
    const levels = [['call wall',g.callWall],['put wall',g.putWall],['flip',g.flip]].filter(([,n])=>valid(n));
    return {t, levels, old:now-t>20*60000||!sessionAt(now).regular||sessionAt(t).key!==sessionAt(now).key, partial:g.truncated===true, spot:g.spot, net:g.totalGex};
  }

  function describe(q, g) {
    if (!g) return 'Options data unavailable. No levels can be compared.';
    const compare = q && !q.old && !g.old && Math.abs(q.t-g.t)<=20*60000;
    const p = compare ? q.price : g.spot;
    const nearest = [...g.levels].sort((a,b)=>Math.abs(a[1]-p)-Math.abs(b[1]-p))[0];
    const basis = compare ? 'Using the recent quote' : 'At the snapshot price of '+money(g.spot);
    const text = !nearest ? 'No level was supplied.' : basis+', the closest level is the '+nearest[0]+' at '+
      money(nearest[1])+' ('+moneyDistance(p, nearest[1])+').';
    const note = g.net===0 ? 'Net exposure was flat.' : g.net>0 ?
      'Positive gamma can soften moves.' : 'Negative gamma can amplify moves in either direction.';
    return text+' '+note+' These are estimates. Price can pass straight through a level.';
  }

  function moneyDistance(p,k) {
    if (Math.abs(k-p)<0.005) return 'at this price';
    return money(Math.abs(k-p))+(k>p?' above':' below');
  }

  if (typeof document==='undefined') {
    if (typeof module!=='undefined') module.exports={normalizeQuote,normalizeMap,describe,symbolOK};
    return;
  }

  const host = document.getElementById('market-comparison');
  if (!host) return;
  const ui = host.attachShadow({mode:'open'});
  ui.innerHTML = `<style>
    :host{display:block;margin:14px auto;max-width:1120px;font:14px/1.5 system-ui,sans-serif;text-align:left}
    details{border-radius:10px;background:#102438;color:#e5f1f7;border:1px solid #39566c;padding:12px 16px}
    summary{cursor:pointer;font-weight:650;color:#a5eddc}p{margin:8px 0}
    .meta,a{font-size:12px;color:#bdd4e5}.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
    button,input{font:inherit;border:1px solid #92b6c8;border-radius:6px;padding:6px 10px}
    input{background:#0d1824;color:white;width:7em;text-transform:uppercase}
    button{cursor:pointer;background:#9ce8d7;color:#102438;font-weight:650}
    button:disabled{opacity:.65}strong{color:#a5eddc;font-variant-numeric:tabular-nums}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:10px;margin:10px 0}
    .cell{background:#0b1a29;padding:10px;border-radius:6px;overflow-wrap:anywhere}
    .cell strong,.cell span{display:block}
  </style><details><summary>ETF options context · GLD / SLV</summary>
  <p>The selected fund has its own price. These levels apply only to the ETF. Spot metals and futures trade at different prices.</p>
  <div class="row"><button type="button">Check now</button>
  <span class="meta" id="status" role="status"></span></div>
  <div class="grid"><div class="cell"><strong id="price"></strong><span class="meta" id="source"></span></div>
  <div class="cell"><strong id="gamma"></strong><span class="meta" id="levels"></span></div></div>
  <p id="meaning"></p><p id="model"></p><div class="meta">Independent reference only. Quotes may be delayed. Checks every 30 seconds while open and visible during US trading hours.
  Options snapshots from <a href="https://algoxflow.com/api" target="_blank" rel="noreferrer">AlgoX Flow</a>
  (<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>) · checked every 15 min.
  Times are Eastern. The experimental score cannot issue trades. <a href="https://samin110597-create.github.io/stock-truth-v2/research/#study" target="_blank" rel="noreferrer">See the historical comparison</a>.</div></details>`;

  const id = name => ui.getElementById(name);
  const details = ui.querySelector('details'), button = ui.querySelector('button');
  const symbol = () => document.getElementById('silver-tab').getAttribute('aria-pressed')==='true' ? 'SLV' : 'GLD';
  const archive = () => false;
  const maps = new Map();
  let config, sequence = 0, selected, timer, last;
  async function get(url) {
    try {
      const r = await fetch(url,{cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer',redirect:'error',signal:AbortSignal.timeout(5200)});
      return r.ok ? await r.json() : null;
    } catch { return null; }
  }
  async function quotes(s) {
    config ??= get(root+'quant/runtime-config.json');
    const base = (await config)?.apiBase;
    if (base==null) config=null;
    const choices = [];
    if (/^https:\/\/stock-truth-data\.[a-z0-9-]+\.workers\.dev$/.test(base)) {
      const a = await get(base+(sessionAt(Date.now()).off?'/v1/quote?symbol=':'/v1/session?symbol=')+s);
      const q = normalizeQuote(a,s,Date.now());
      if (q && !q.old) return a;
      if (q) choices.push(a);
    }
    for (const kind of ['s','e']) {
      const v = (await get('https://api.stockanalysis.com/api/quotes/'+kind+'/'+s))?.data;
      if (!v || (v.symbol && v.symbol!==s) || !valid(v.ts)) continue;
      const a = {symbol:s,price:v.p,as_of:v.ts/1000,provider:'Stock Analysis · public feed',currency:v.currency};
      if (normalizeQuote(a,s,Date.now())) { choices.push(a); break; }
    }
    if (!choices.some(q=>Date.now()-q.as_of*1000<=90000)) {
      const saved = await get(root+'data/raw/'+s+'.json');
      // Legacy quotes inherit the symbol only from a matching Q-State envelope.
      const candidate = {symbol:s,...saved?.quote};
      if (saved?.symbol===s && normalizeQuote(candidate,s,Date.now())) {
        choices.push({...candidate, provider:'Saved Q-State · '+candidate.provider});
      }
    }
    return choices.sort((a,b)=>b.as_of-a.as_of)[0];
  }
  function mapFor(s) {
    const key = 'option-context-v1:'+s;
    let old = maps.get(s);
    if (!old) { try { old = JSON.parse(sessionStorage.getItem(key)); } catch {} }
    const now = Date.now();
    if (old && old.time<=now && now-old.time<900000) return old.value;
    const value = get('https://algoxflow.com/api/gexmap?ticker='+s);
    maps.set(s,{time:now,value});
    value.then(v=>{try{sessionStorage.setItem(key,JSON.stringify({time:now,value:v}));}catch{}});
    return value;
  }
  const refs=new Map();
  function eligibleMap(x,s,t=Date.now()) {
    const g=normalizeMap(x,s,t);
    if(!g||g.partial||g.old||!sessionAt(t).regular||sessionAt(g.t).key!==sessionAt(t).key)return null;
    return pressure(x.strikes);
  }
  async function sample(s) {
    if(!symbolOK(s))return null;
    const [quote,map]=await Promise.all([quotes(s),mapFor(s)]);
    return {quote,map};
  }
  function context(s,sample,mark,t=Date.now()) {
    const q=normalizeQuote(sample?.quote,s,t);
    const g=normalizeMap(sample?.map,s,t);
    const p=eligibleMap(sample?.map,s,t);
    const move=q && !q.old && valid(mark) ? q.price/mark-1 : null;
    return {q,g,move,pressure:p,delta:adjustment(p,move)};
  }
  globalThis.marketResearch={sample,context,sessionAt,rankScore,candidate,eligibleMap,quotes,mapFor,
    forecast(s,base,previousClose){
      refs.set(s,{base,previousClose});
      if(last?.s===s)paint();
    }};
  function paint() {
    if (!last) return;
    const {s,price,options} = last, now = Date.now();
    const q = normalizeQuote(price,s,now), g = normalizeMap(options,s,now);
    id('price').textContent = s+' · '+(q ? money(q.price)+(q.old?' · older quote':' · recent quote') : 'quote unavailable');
    id('source').textContent = q ? sessionAt(q.t).name+' · '+q.source+' · '+stamp(q.t) : 'No usable US price returned.';
    id('gamma').textContent = g ? (g.old?'Older map':'Snapshot')+(g.partial?' · partial':' · sampled')+' · '+stamp(g.t) : 'No usable map';
    id('levels').textContent = g ? g.levels.map(([l,p])=>l+' '+money(p)).join(' · ') : '';
    id('meaning').textContent = describe(q,g);
    const r=refs.get(s);
    const x=context(s,{quote:price,map:options},r?.previousClose,now);
    const alt=r ? candidate(r.base,x.pressure,x.move) : null;
    id('model').textContent = !r ? '' : alt ?
      'Experimental daily score · '+(100*r.base).toFixed(1)+' original / '+(100*alt.value).toFixed(1)+' with GEX. Positive leans up, negative leans down. These are points, not odds. The original stays in control.' :
      'GEX adjustment withheld. It needs a recent price, a previous close and a same-session options map with no truncation flag.';
  }
  function clear() {
    last = null;
    for (const name of ['price','source','gamma','levels','meaning','model','status']) id(name).textContent='';
  }
  async function refresh() {
    const s=symbol(), seq=++sequence;
    clearTimeout(timer);
    if (s!==selected || archive()) clear();
    button.disabled=false;
    selected=s;
    if (archive() || !details.open || document.hidden) return;
    if (!symbolOK(s)) {id('status').textContent='Choose a US stock or ETF ticker.';button.disabled=false;return;}
    button.disabled=true;
    id('status').textContent='Checking '+s+'…';
    const [price,options]=await Promise.all([quotes(s),mapFor(s)]);
    if (seq!==sequence || s!==symbol() || archive()) return;
    button.disabled=false;
    last={s,price,options};
    paint();
    id('status').textContent='Checked '+stamp(Date.now());
    timer=setTimeout(refresh,sessionAt(Date.now()).off?300000:30000);
  }
  button.onclick=refresh;
  details.ontoggle=refresh;
  document.addEventListener('visibilitychange',refresh);
  for (const tab of ['gold-tab','silver-tab']) document.getElementById(tab).addEventListener('click',()=>setTimeout(()=>{if(!archive())details.open=true;refresh()},0));
  // Detect changes made programmatically by the host, including archive mode.
  setInterval(()=>{
    const blocked = archive();
    host.hidden=blocked;
    host.style.display=blocked?'none':'';
    if (blocked) { if (selected!==null) {++sequence;clearTimeout(timer);selected=null;clear();button.disabled=false;} return; }
    if (!details.open) return;
    if (symbol()!==selected) { ++sequence;clearTimeout(timer);clear();button.disabled=false;selected=symbol();id('status').textContent='Updating ticker…';timer=setTimeout(refresh,700); }
    else paint();
  },1000);
})();
