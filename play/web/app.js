"use strict";

// Card ids follow the engine: id = rank * 4 + suit for 0..51 (rank 0 = "2",
// 12 = "A"; suit 0..3 = spade, heart, club, diamond), 52 = small joker,
// 53 = big joker. The heart of the level rank is the wild card (逢人配).
const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
const SUITS = ["♠", "♥", "♣", "♦"];
const SEAT_NAMES = ["你", "下家", "队友", "上家"];
const OUT_NAMES = ["", "头游", "二游", "三游", "末游"];
const HUMAN = 0;
const PHASE_PLAY = 3, PHASE_ROUND_END = 4;

const $ = (id) => document.getElementById(id);
const SPEED = /[?&]fast\b/.test(location.search) ? 0.02 : 1;   // ?fast for testing
const sleep = (ms) => new Promise((r) => setTimeout(r, ms * SPEED));

const S = {
  gameId: null,
  eventCount: 0,
  view: null,
  round: 0,
  level: 0,
  hand: [],            // [{uid, id}]
  groups: [],          // custom columns: [[uid...]]
  selected: new Set(),
  fresh: new Set(),    // uids received by tribute this round
  nextUid: 1,
  busy: false,
  hints: null, hintIdx: -1, hintKey: -1,
  sfIdx: -1,
  log: [],
  played: new Array(54).fill(0),   // cards played this round, every seat
  insight: null, insightKey: -1,   // model view from this seat at the last decision
  since: { 1: [], 2: [], 3: [] },  // cards each seat played after that view
  modelBrand: "Borel",
  modelName: "",
};

function applyBrand(data) {
  if (!data) return;
  if (data.model_brand) S.modelBrand = data.model_brand;
  if (data.model) S.modelName = data.model;
  const tier = S.modelBrand.replace(/^Borel\s*/i, "");
  const tierEl = $("brand-tier");
  if (tierEl) tierEl.textContent = tier;
  const brandEl = $("brand");
  if (brandEl) brandEl.title = S.modelName ? `${S.modelBrand} (${S.modelName}) · GuanZero` : `${S.modelBrand} · GuanZero`;
  document.title = `${S.modelBrand} · GuanZero 掼蛋`;
}

// ---------- card helpers ----------
const isJoker = (id) => id >= 52;
const rankOf = (id) => (id >= 52 ? -1 : id >> 2);
const suitOf = (id) => id & 3;
const isWild = (id) => id < 52 && rankOf(id) === S.level && suitOf(id) === 1;
function power(id) {
  if (id === 53) return 16;
  if (id === 52) return 15;
  return rankOf(id) === S.level ? 13 : rankOf(id);
}
function cardName(id) {
  if (id === 53) return "大王";
  if (id === 52) return "小王";
  return SUITS[suitOf(id)] + RANKS[rankOf(id)];
}

function cardEl(id) {
  const el = document.createElement("div");
  el.className = "card";
  if (id >= 52) {
    el.classList.add("joker");
    if (id === 53) el.classList.add("red");
    el.innerHTML = `<span class="rk">JOKER</span><span class="big">${id === 53 ? "大" : "小"}</span>`;
    return el;
  }
  const s = suitOf(id);
  if (s === 1 || s === 3) el.classList.add("red");
  if (rankOf(id) === S.level) el.classList.add("level");
  el.innerHTML = `<span class="corner"><span class="rk">${RANKS[rankOf(id)]}</span><span class="st">${SUITS[s]}</span></span><span class="big">${SUITS[s]}</span>`;
  if (isWild(id)) {
    el.classList.add("wild");
    el.insertAdjacentHTML("beforeend", `<span class="wild-tag">配</span>`);
  }
  return el;
}

function miniRow(ids) {
  const row = document.createElement("div");
  row.className = "mini-row";
  ids.forEach((id) => row.appendChild(cardEl(id)));
  return row;
}

// ---------- network ----------
async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({ error: "服务器无响应" }));
  if (data.lost) {
    localStorage.removeItem("gz-game");
    S.gameId = null;
  }
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// ---------- hand bookkeeping ----------
function syncHand(ids, round) {
  if (round !== S.round) {
    S.round = round;
    S.hand = [];
    S.groups = [];
    S.selected.clear();
    S.fresh.clear();
  }
  const want = new Map();
  ids.forEach((id) => want.set(id, (want.get(id) || 0) + 1));
  const have = new Map();
  S.hand.forEach((c) => have.set(c.id, (have.get(c.id) || 0) + 1));
  // Remove surplus copies, selected ones first (those were just played).
  const order = [...S.hand].sort((a, b) => (S.selected.has(b.uid) ? 1 : 0) - (S.selected.has(a.uid) ? 1 : 0));
  const removed = new Set();
  for (const c of order) {
    const surplus = (have.get(c.id) || 0) - (want.get(c.id) || 0);
    if (surplus > 0) {
      removed.add(c.uid);
      have.set(c.id, have.get(c.id) - 1);
    }
  }
  S.hand = S.hand.filter((c) => !removed.has(c.uid));
  const added = [];
  for (const [id, n] of want) {
    for (let k = have.get(id) || 0; k < n; k++) {
      const c = { uid: S.nextUid++, id };
      S.hand.push(c);
      added.push(c.uid);
    }
  }
  if (S.hand.length !== added.length) added.forEach((u) => S.fresh.add(u)); // only mid-round arrivals
  removed.forEach((u) => { S.selected.delete(u); S.fresh.delete(u); });
  S.groups = S.groups.map((g) => g.filter((u) => !removed.has(u))).filter((g) => g.length);
}

function columns() {
  const byUid = new Map(S.hand.map((c) => [c.uid, c]));
  const inGroup = new Set(S.groups.flat());
  const cols = S.groups.map((g) => ({ custom: true, cards: g.map((u) => byUid.get(u)).filter(Boolean) }));
  const buckets = new Map();
  for (const c of S.hand) {
    if (inGroup.has(c.uid)) continue;
    const key = power(c.id);
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(c);
  }
  [...buckets.keys()].sort((a, b) => b - a).forEach((k) => {
    const cards = buckets.get(k).sort((a, b) => (isWild(a.id) - isWild(b.id)) || (suitOf(a.id) - suitOf(b.id)));
    cols.push({ custom: false, cards });
  });
  return cols;
}

// ---------- rendering ----------
function fitHand(ncols) {
  const wrap = $("hand-wrap");
  const avail = wrap.clientWidth - 8;
  const small = window.innerWidth <= 760 || window.innerHeight <= 560;
  const maxW = small ? 50 : 66;
  let w = Math.floor(avail / (Math.max(ncols, 1) * 0.82 + 0.18 + S.groups.length * 0.2));
  w = Math.max(30, Math.min(maxW, w));
  const hand = $("hand");
  hand.style.setProperty("--card-w", w + "px");
  hand.style.setProperty("--card-h", Math.round(w * 1.42) + "px");
  hand.style.fontSize = Math.round(w * 0.24) + "px";
  return { w, h: Math.round(w * 1.42), step: Math.round(w * (small ? 0.42 : 0.38)) };
}

function renderHand() {
  const cols = columns();
  const { h, step } = fitHand(cols.length);
  const hand = $("hand");
  hand.innerHTML = "";
  for (const col of cols) {
    const el = document.createElement("div");
    el.className = "col" + (col.custom ? " custom" : "");
    el.style.height = h + (col.cards.length - 1) * step + "px";
    col.cards.forEach((c, i) => {
      const ce = cardEl(c.id);
      ce.style.top = i * step + "px";
      ce.style.zIndex = i + 1;
      ce.dataset.uid = c.uid;
      if (S.selected.has(c.uid)) ce.classList.add("sel");
      if (S.fresh.has(c.uid)) ce.classList.add("new");
      el.appendChild(ce);
    });
    hand.appendChild(el);
  }
  if (S.showInsight) renderSubject();
}

function setZone(seat, entry, fresh) {
  const z = $("zone-" + seat);
  z.innerHTML = "";
  z.classList.remove("fresh");
  if (!entry) return;
  if (entry.pass) {
    z.innerHTML = `<div class="zone-pass">${entry.forced ? "要不起" : "不出"}</div>`;
  } else {
    const label = document.createElement("div");
    label.className = "zone-label" + (/炸|同花顺|天王/.test(entry.type || "") ? " bomb" : "");
    label.textContent = entry.type || "";
    z.appendChild(label);
    z.appendChild(miniRow(entry.cards));
  }
  if (fresh) { void z.offsetWidth; z.classList.add("fresh"); }
}

function setCount(seat, n) {
  if (seat === HUMAN) return;
  const el = $("count-" + seat);
  el.textContent = n;
  el.classList.toggle("low", n > 0 && n <= 10);
}

function setBadge(seat, text) {
  (seat === HUMAN ? $("me-badge") : $("badge-" + seat)).textContent = text || "";
}

function setTurn(seat) {
  for (const s of [1, 2, 3]) {
    $("seat-" + s).classList.toggle("turn", s === seat);
    $("seat-" + s).classList.toggle("thinking", s === seat && S.busy);
  }
}

function renderLevels(v) {
  S.level = RANKS.indexOf(v.level);
  $("lvl-now").textContent = "打 " + v.level;
  $("lvl-us").textContent = v.levels[0];
  $("lvl-them").textContent = v.levels[1];
  $("round-no").textContent = `第 ${v.round} 局`;
}

function renderSnapshot(v) {
  S.view = v;
  renderLevels(v);
  syncHand(v.hand, v.round);
  if (v.played) S.played = v.played.slice();
  for (const s of [1, 2, 3]) setCount(s, v.counts[s]);
  for (let s = 0; s < 4; s++) {
    const pos = v.finished.indexOf(s);
    setBadge(s, pos >= 0 ? OUT_NAMES[pos + 1] : "");
    setZone(s, v.trick[String(s)], false);
  }
  renderHand();
  renderControls();
  renderCounter();
  renderInsight();
}

function renderControls() {
  const v = S.view;
  const p = v && v.pending;
  const myTurn = !!p && !S.busy;
  $("btn-pass").classList.toggle("hidden", !(p && p.kind === "play"));
  $("btn-hint").classList.toggle("hidden", !(p && p.kind === "play"));
  $("btn-play").classList.toggle("hidden", !(p && p.kind === "play"));
  $("btn-tribute").classList.toggle("hidden", !(p && p.kind !== "play"));
  $("btn-pass").disabled = !myTurn || !p.can_pass;
  $("btn-hint").disabled = !myTurn;
  $("btn-play").disabled = !myTurn;
  $("btn-tribute").disabled = !myTurn;
  let text = "";
  if (!v) text = "";
  else if (v.match_over) text = "比赛结束";
  else if (v.phase === PHASE_ROUND_END) text = "本局结束";
  else if (S.busy) text = v.to_move > 0 ? `${SEAT_NAMES[v.to_move]}思考中…` : "";
  else if (p && p.kind === "play") text = p.lead ? "轮到你出牌（你先出）" : "轮到你出牌";
  else if (p && p.kind === "tribute") { text = "请选一张最大的牌进贡"; $("btn-tribute").textContent = "进贡"; }
  else if (p && p.kind === "back") { text = "请选一张 10 以下的非级牌还贡"; $("btn-tribute").textContent = "还贡"; }
  else if (v.to_move > 0) text = `等待${SEAT_NAMES[v.to_move]}…`;
  $("prompt").textContent = text;
  setTurn(v && !v.pending && v.phase !== PHASE_ROUND_END ? v.to_move : -1);
}

// ---------- events ----------
function logLine(html, cls) {
  S.log.push(`<div class="${cls || ""}">${html}</div>`);
  if (S.log.length > 600) S.log.splice(0, S.log.length - 600);
  if (!$("log-panel").classList.contains("hidden")) renderLog();
}
function renderLog() {
  const body = $("log-body");
  body.innerHTML = S.log.join("");
  body.scrollTop = body.scrollHeight;
}

let toastTimer = null;
function toast(text, ms = 1800) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

async function playEvents(events) {
  for (const ev of events) {
    if (ev.kind === "round_start") {
      for (let s = 0; s < 4; s++) { setZone(s, null); setBadge(s, ""); }
      [1, 2, 3].forEach((s) => setCount(s, 27));
      S.played.fill(0);
      S.insight = null; S.insightKey = -1;
      renderCounter();
      renderInsight();
      renderLevels({ ...S.view, ...ev });
      logLine(`第 ${ev.round} 局 · 打 ${ev.level}（我方 ${ev.levels[0]} / 对方 ${ev.levels[1]}）`, "round-sep");
      toast(`第 ${ev.round} 局 · 打 ${ev.level}`, 1400);
      await sleep(700);
    } else if (ev.kind === "anti_tribute") {
      logLine("抗贡：本局不进贡");
      toast("抗贡！本局不进贡", 1800);
      await sleep(1200);
    } else if (ev.kind === "tribute" || ev.kind === "back") {
      const verb = ev.kind === "tribute" ? "进贡" : "还贡";
      const msg = `${SEAT_NAMES[ev.from]} ${verb} ${cardName(ev.card)} 给 ${SEAT_NAMES[ev.to]}`;
      logLine(msg, ev.from === HUMAN || ev.to === HUMAN ? "me" : "");
      $("center-msg").innerHTML = "";
      $("center-msg").append(msg, miniRow([ev.card]));
      await sleep(1300);
      $("center-msg").innerHTML = "";
    } else if (ev.kind === "play") {
      if (ev.new_trick) for (let s = 0; s < 4; s++) setZone(s, null);
      setZone(ev.seat, ev, true);
      setCount(ev.seat, ev.left);
      ev.cards.forEach((c) => { S.played[c]++; });
      if (ev.seat !== HUMAN && ev.cards.length) S.since[ev.seat].push(...ev.cards);
      renderCounter();
      if (ev.seat !== HUMAN) renderGuess(ev.seat, ev.left);
      const who = SEAT_NAMES[ev.seat];
      if (ev.pass) logLine(`${who}：${ev.forced ? "要不起" : "不出"}`, ev.seat === HUMAN ? "me" : "");
      else logLine(`${who}：${ev.type} ${ev.cards.map(cardName).join(" ")}`, ev.seat === HUMAN ? "me" : "");
      if (ev.out) {
        setBadge(ev.seat, OUT_NAMES[ev.out]);
        if (S.view && ev.out === 1) { S.view = { ...S.view, finished: [ev.seat] }; renderWin(); }
        logLine(`${who} ${OUT_NAMES[ev.out]}！`);
        toast(`${who} ${OUT_NAMES[ev.out]}！`, 1400);
      }
      const next = (ev.seat + 1) % 4;
      setTurn(next === HUMAN ? -1 : next);
      if (ev.seat === HUMAN) await sleep(250);
      else await sleep(ev.forced ? 380 : ev.out ? 1200 : 850);
    } else if (ev.kind === "round_end") {
      await sleep(500);
    }
  }
}

async function handle(data) {
  applyBrand(data);
  const events = data.events || [];
  S.eventCount = data.event_count;
  // Hand changes are the player's own; show them at once, then replay the table.
  S.view = data;
  syncHand(data.hand, data.round);
  for (const ev of events) {
    if ((ev.kind === "tribute" || ev.kind === "back") && ev.to === HUMAN) {
      const c = S.hand.find((x) => x.id === ev.card && !S.fresh.has(x.uid));
      if (c) S.fresh.add(c.uid);
    }
  }
  renderHand();
  S.busy = true;
  renderControls();
  try {
    await playEvents(events);
  } finally {
    S.busy = false;
  }
  renderSnapshot(data);
  refreshInsight();
  if (data.result && (data.phase === PHASE_ROUND_END || data.match_over)) showResult(data);
}

async function send(path, extra) {
  if (S.busy) return null;
  S.busy = true;
  renderControls();
  try {
    const data = await api(path, { id: S.gameId, since: S.eventCount, ...extra });
    S.busy = false;
    return data;
  } catch (e) {
    S.busy = false;
    renderControls();
    toast(e.message, 2600);
    if (!S.gameId) showWelcome();
    return null;
  }
}

// ---------- actions ----------
function selectedIds() {
  return S.hand.filter((c) => S.selected.has(c.uid)).map((c) => c.id);
}

async function doPlay(reading) {
  const cards = selectedIds();
  if (!cards.length) { toast("请先选牌"); return; }
  const data = await send("/api/play", { cards, reading });
  if (!data) return;
  if (data.ok === false && data.choose) {
    S.view = data;
    renderControls();
    chooseReading(data.choose);
    return;
  }
  S.hints = null;
  S.fresh.clear();
  await handle(data);
}

async function doPass() {
  const data = await send("/api/play", { cards: [] });
  if (!data) return;
  S.selected.clear();
  S.hints = null;
  await handle(data);
}

async function doTribute() {
  const cards = selectedIds();
  if (cards.length !== 1) { toast("请选择一张牌"); return; }
  const data = await send("/api/play", { cards });
  if (!data) return;
  await handle(data);
}

async function loadHints() {
  if (!S.hints || S.hintKey !== S.eventCount) {
    const key = S.eventCount;
    const data = await api("/api/hint", { id: S.gameId });
    if (key !== S.eventCount) return [];
    S.hints = data.hints;
    S.hintKey = key;
    S.hintIdx = -1;
  }
  return S.hints;
}

async function doHint() {
  if (S.busy) return;
  let plays;
  try { plays = (await loadHints()).filter((h) => !h.pass); } catch (e) { toast(e.message); return; }
  if (!plays.length) { toast("没有能大过的牌，只能不出"); return; }
  S.hintIdx = (S.hintIdx + 1) % plays.length;
  const hint = plays[S.hintIdx];
  selectIds(hint.cards);
  toast(hint.type + (S.hintIdx === 0 ? "，再点提示换下一种" : ""), 1600);
}

// ---------- card counter ----------
S.showCounter = localStorage.getItem("gz-counter") !== "0";

// Columns in hand order: big joker, small joker, the level rank, then A down to 2.
function counterRanks() {
  const ranks = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0].filter((r) => r !== S.level);
  return [{ label: "大王", ids: [53] }, { label: "小王", ids: [52] },
    { label: RANKS[S.level], ids: [0, 1, 2, 3].map((s) => S.level * 4 + s), level: true },
    ...ranks.map((r) => ({ label: RANKS[r], ids: [0, 1, 2, 3].map((s) => r * 4 + s) }))];
}

function renderCounter() {
  document.body.classList.toggle("counter-on", S.showCounter);
  $("btn-counter").classList.toggle("on", S.showCounter);
  const box = $("counter");
  if (!S.showCounter || !S.view) { box.innerHTML = ""; return; }
  const mine = new Array(54).fill(0);
  S.hand.forEach((c) => { mine[c.id]++; });
  const left = (id) => Math.max(0, 2 - S.played[id] - mine[id]);
  const cells = counterRanks().map((col) => {
    const n = col.ids.reduce((a, id) => a + left(id), 0);
    const wild = col.level ? left(S.level * 4 + 1) : 0;
    const cls = "cc" + (n === 0 ? " zero" : "") + (col.level ? " lvl" : "") + (col.ids[0] >= 52 ? " jk" : "");
    const tip = col.level ? ` title="其中红桃（配）${wild} 张"` : "";
    return `<div class="${cls}"${tip}><span class="cl">${col.label}</span><span class="cn">${n}</span>${col.level && wild ? `<span class="cw">配${wild}</span>` : ""}</div>`;
  });
  box.innerHTML = cells.join("");
}

// ---------- AI view (model predictions from this seat) ----------
// Every number comes from the same checkpoint sitting in your seat, at your
// latest play decision: its move probabilities, who it expects to lead the
// next trick after each play, its round win estimate and a projected hand for
// each other seat. Off by default so the table looks normal.
S.showInsight = localStorage.getItem("gz-insight") === "1";
const LEAD_NAMES = ["你", "下家", "队友", "上家"];

function myPlayTurn() {
  const v = S.view;
  return !!(v && v.pending && v.pending.kind === "play" && !S.busy);
}

const pct = (p) => (p < 0.005 ? "<1%" : p > 0.995 && p < 1 ? ">99%" : Math.round(p * 100) + "%");

async function refreshInsight() {
  document.body.classList.toggle("insight-on", S.showInsight);
  $("btn-ai").classList.toggle("on", S.showInsight);
  if (S.showInsight && myPlayTurn() && S.insightKey !== S.eventCount) {
    const key = S.eventCount;
    try {
      const data = await api("/api/insight", { id: S.gameId });
      if (key !== S.eventCount) return;
      S.insight = data.insight;
      S.insightKey = key;
      S.since = { 1: [], 2: [], 3: [] };
    } catch (e) { toast(e.message); }
  }
  renderInsight();
}

function guessCard(id, conf) {
  const el = document.createElement("div");
  el.className = "gcard" + (id === 53 || (id < 52 && (suitOf(id) & 1)) ? " red" : "") + (isWild(id) ? " wild" : "");
  el.style.opacity = (0.3 + 0.7 * Math.min(1, conf)).toFixed(2);
  el.textContent = id === 53 ? "大" : id === 52 ? "小" : RANKS[rankOf(id)] + SUITS[suitOf(id)];
  el.title = `${cardName(id)}：把握 ${Math.round(conf * 100)}%`;
  return el;
}

// The projected hand at the last decision, minus what that seat played since.
function guessedHand(seat, count) {
  const base = S.insight && S.insight.hands && S.insight.hands[String(seat)];
  if (!base) return null;
  const cards = base.map(([id, conf]) => ({ id, conf }));
  for (const id of S.since[seat]) {
    const i = cards.findIndex((c) => c.id === id);
    if (i >= 0) cards.splice(i, 1);
  }
  // A play the projection missed leaves surplus cards: drop the least certain.
  while (cards.length > count) {
    let k = 0;
    cards.forEach((c, i) => { if (c.conf < cards[k].conf) k = i; });
    cards.splice(k, 1);
  }
  return cards;
}

function renderGuess(seat, count) {
  const box = $("guess-" + seat);
  if (!S.showInsight) { box.innerHTML = ""; return; }
  if (count === undefined) count = S.view ? S.view.counts[seat] : 27;
  const cards = guessedHand(seat, count);
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "g-head";
  head.innerHTML = `<span>AI 猜${LEAD_NAMES[seat]}的牌</span><span class="lead-chip" id="lead-${seat}"></span>`;
  box.appendChild(head);
  if (!count) { box.insertAdjacentHTML("beforeend", `<div class="g-empty">已出完</div>`); return; }
  if (!cards) { box.insertAdjacentHTML("beforeend", `<div class="g-empty">轮到你出牌时更新</div>`); return; }
  const cols = new Map();
  for (const c of cards) {
    const key = power(c.id);
    if (!cols.has(key)) cols.set(key, []);
    cols.get(key).push(c);
  }
  const wrap = document.createElement("div");
  wrap.className = "g-cols";
  let depth = 1;
  [...cols.keys()].sort((a, b) => b - a).forEach((k) => {
    const col = document.createElement("div");
    col.className = "g-col";
    const list = cols.get(k).sort((a, b) => b.conf - a.conf);
    depth = Math.max(depth, list.length);
    list.forEach((c, i) => {
      const el = guessCard(c.id, c.conf);
      el.style.top = `calc(var(--g-step) * ${i})`;
      col.appendChild(el);
    });
    col.style.height = `calc(var(--g-h) + var(--g-step) * ${list.length - 1})`;
    wrap.appendChild(col);
  });
  wrap.style.height = `calc(var(--g-h) + var(--g-step) * ${depth - 1})`;
  box.appendChild(wrap);
}

// The play the lead estimates refer to: the selected cards when they form a
// legal play, otherwise the model's own first choice.
function subjectPlay() {
  const plays = S.insight && S.insight.plays;
  if (!plays || !plays.length) return null;
  const ids = selectedIds().sort((a, b) => a - b);
  if (ids.length) {
    const key = ids.join(",");
    const match = plays.find((p) => !p.pass && [...p.cards].sort((a, b) => a - b).join(",") === key);
    return match ? { play: match, mine: true } : { play: null, mine: true };
  }
  return { play: plays[0], mine: false };
}

function renderSubject() {
  const box = $("me-insight");
  const live = S.showInsight && myPlayTurn() && S.insight && S.insightKey === S.eventCount;
  for (const s of [1, 2, 3]) {
    const chip = $("lead-" + s);
    if (chip) chip.textContent = "";
  }
  $("me-lead").textContent = "";
  if (!S.showInsight) { box.innerHTML = ""; return; }
  if (!live) {
    box.innerHTML = `<div class="mi-title">AI 视角</div><div class="mi-dim">轮到你出牌时，这里显示模型在你位置上的判断。</div>`;
    return;
  }
  const sub = subjectPlay();
  box.innerHTML = "";
  if (!sub || !sub.play) {
    box.innerHTML = `<div class="mi-title">你选的牌</div><div class="mi-dim">${sub ? "这几张不是一手合法的牌" : ""}</div>`;
    return;
  }
  const p = sub.play;
  const title = document.createElement("div");
  title.className = "mi-title";
  title.innerHTML = `${sub.mine ? "你选的" : "Borel 首选"} <b>${p.type}</b> <span class="mi-prob">Borel 选它 ${pct(p.prob)}</span>`;
  box.appendChild(title);
  if (p.cards.length) box.appendChild(miniRow(p.cards));
  if (p.lead) {
    const best = [0, 1, 2, 3].reduce((a, b) => (p.lead[b] > p.lead[a] ? b : a), 0);
    const line = document.createElement("div");
    line.className = "mi-lead";
    line.innerHTML = `出完后下一墩：<b>${LEAD_NAMES[best]}先出 ${pct(p.lead[best])}</b>` +
      (p.lead[4] >= 0.01 ? ` · 本局结束 ${pct(p.lead[4])}` : "");
    box.appendChild(line);
    for (const s of [1, 2, 3]) {
      const chip = $("lead-" + s);
      if (chip) { chip.textContent = `下墩先出 ${pct(p.lead[s])}`; chip.classList.toggle("top", s === best); }
    }
    $("me-lead").textContent = `你下墩先出 ${pct(p.lead[0])}`;
    $("me-lead").classList.toggle("top", best === 0);
  }
}

function renderWin() {
  const pill = $("win-pill");
  let ins = S.insight;
  // The first seat out decides which team wins the round.
  const first = S.view && S.view.finished && S.view.finished.length ? S.view.finished[0] : -1;
  if (ins && first >= 0) ins = { win: first % 2 === 0 ? 1 : 0, win_settled: true };
  if (!S.showInsight || !ins || (ins.win === undefined && ins.levels === undefined)) { pill.innerHTML = ""; return; }
  const parts = [];
  if (ins.win !== undefined) {
    const label = ins.win_settled ? (ins.win ? "我方已拿头游" : "对方已拿头游") : `我方胜率 <b>${pct(ins.win)}</b>`;
    parts.push(`${label}<span class="win-bar"><span style="width:${(ins.win * 100).toFixed(0)}%"></span></span>`);
  }
  if (ins.levels !== undefined && !ins.win_settled) {
    const v = ins.levels;
    parts.push(`<span class="win-lv">预计 ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} 级</span>`);
  }
  pill.innerHTML = parts.join("");
}

function renderAIList() {
  const body = $("ai-body");
  if (!S.showInsight) { body.innerHTML = ""; return; }
  const live = myPlayTurn() && S.insight && S.insightKey === S.eventCount;
  if (!live) {
    body.innerHTML = `<div class="ai-empty">轮到你出牌时，这里列出 Borel 在你这个位置上出每一手牌的概率。</div>`;
    return;
  }
  const list = S.insight.plays;
  body.innerHTML = "";
  const top = list.filter((h, i) => i < 3 || h.prob >= 0.01).slice(0, 6);
  for (const h of top) {
    const row = document.createElement("div");
    row.className = "ai-row" + (h.pass ? " pass" : "");
    const p = h.prob < 0.001 ? "<0.1" : (h.prob * 100).toFixed(h.prob >= 0.1 ? 0 : 1);
    row.innerHTML = `<div class="ai-bar" style="width:${Math.max(1, h.prob * 100)}%"></div>
      <span class="ai-pct">${p}%</span><span class="ai-type">${h.type}</span>`;
    if (h.cards.length) row.appendChild(miniRow(h.cards));
    row.onclick = () => {
      if (h.pass) { S.selected.clear(); renderHand(); toast("Borel 认为可以不出：点「不出」"); }
      else selectIds(h.cards);
    };
    body.appendChild(row);
  }
  if (list.length > top.length) {
    const rest = list.slice(top.length).reduce((a, h) => a + h.prob, 0);
    body.insertAdjacentHTML("beforeend",
      `<div class="ai-empty">其余 ${list.length - top.length} 种合计 ${rest < 0.001 ? "<0.1" : (rest * 100).toFixed(1)}%</div>`);
  }
}

function renderInsight() {
  document.body.classList.toggle("insight-on", S.showInsight);
  for (const s of [1, 2, 3]) renderGuess(s);
  renderWin();
  renderAIList();
  renderSubject();
}

function selectIds(ids) {
  S.selected.clear();
  const pool = [...S.hand];
  // Prefer cards already grouped together, so a hint picks from the player's arrangement.
  for (const id of ids) {
    const i = pool.findIndex((c) => c.id === id);
    if (i >= 0) { S.selected.add(pool[i].uid); pool.splice(i, 1); }
  }
  renderHand();
}

function straightFlushes() {
  const wilds = S.hand.filter((c) => isWild(c.id));
  const out = [];
  for (let suit = 0; suit < 4; suit++) {
    for (let start = -1; start <= 8; start++) {
      const pick = [];
      let missing = 0;
      for (let k = 0; k < 5; k++) {
        const r = start + k < 0 ? 12 : start + k;
        const c = S.hand.find((x) => x.id === r * 4 + suit && !isWild(x.id) && !pick.includes(x));
        if (c) pick.push(c); else missing++;
      }
      if (missing <= wilds.length && missing < 5) {
        out.push({ missing, cards: [...pick, ...wilds.slice(0, missing)], start });
      }
    }
  }
  out.sort((a, b) => a.missing - b.missing || b.start - a.start);
  return out;
}

function doSF() {
  const list = straightFlushes();
  if (!list.length) { toast("手里没有同花顺"); return; }
  S.sfIdx = (S.sfIdx + 1) % list.length;
  S.selected = new Set(list[S.sfIdx].cards.map((c) => c.uid));
  renderHand();
  toast(`同花顺 ${S.sfIdx + 1}/${list.length}${list[S.sfIdx].missing ? "（用了逢人配）" : ""}，可点「理牌」放到一起`, 2000);
}

function doGroup() {
  if (!S.selected.size) { toast("先选中要放在一起的牌"); return; }
  const pick = S.hand.filter((c) => S.selected.has(c.uid)).map((c) => c.uid);
  S.groups = S.groups.map((g) => g.filter((u) => !S.selected.has(u))).filter((g) => g.length);
  S.groups.push(pick);
  S.selected.clear();
  renderHand();
}

function doReset() {
  S.groups = [];
  S.selected.clear();
  renderHand();
}

// ---------- modals ----------
function modal(html, buttons) {
  $("modal-body").innerHTML = "";
  if (typeof html === "string") $("modal-body").innerHTML = html;
  else $("modal-body").appendChild(html);
  const actions = $("modal-actions");
  actions.innerHTML = "";
  for (const b of buttons || []) {
    const el = document.createElement("button");
    el.className = "act " + (b.cls || "gold");
    el.textContent = b.text;
    el.onclick = () => { closeModal(); b.onclick && b.onclick(); };
    actions.appendChild(el);
  }
  $("modal").classList.remove("hidden");
}
function closeModal() { $("modal").classList.add("hidden"); }

function chooseReading(options) {
  const box = document.createElement("div");
  box.innerHTML = `<h2>这手牌有几种出法</h2><p>你用到了逢人配，请选择要出的牌型：</p>`;
  const list = document.createElement("div");
  list.className = "choice-list";
  for (const o of options) {
    const b = document.createElement("button");
    b.textContent = o.label;
    b.onclick = () => { closeModal(); doPlay(o.index); };
    list.appendChild(b);
  }
  box.appendChild(list);
  modal(box, [{ text: "取消", cls: "gray" }]);
}

function showResult(v) {
  const r = v.result;
  const usWin = r.winning_team === 0;
  const box = document.createElement("div");
  const title = v.match_over
    ? (v.winner === 0 ? "🎉 比赛结束：你们赢了！" : "比赛结束：Borel 对手赢了")
    : (usWin ? `本局我方胜，升 ${r.gain} 级` : `本局对方胜，升 ${r.gain} 级`);
  box.innerHTML = `<h2 class="${(v.match_over ? v.winner === 0 : usWin) ? "win" : ""}">${title}</h2>`;
  const table = document.createElement("table");
  r.order.forEach((seat, i) => {
    const tr = document.createElement("tr");
    const team = seat % 2 === 0 ? "我方" : "对方";
    tr.innerHTML = `<td>${OUT_NAMES[i + 1]}</td><td>${SEAT_NAMES[seat]}（${team}）</td><td></td>`;
    if (r.hands[seat].length) tr.lastChild.appendChild(miniRow(r.hands[seat]));
    table.appendChild(tr);
  });
  box.appendChild(table);
  const p = document.createElement("p");
  p.textContent = `级数：我方 ${r.levels[0]}，对方 ${r.levels[1]}。`;
  box.appendChild(p);
  if (v.match_over) {
    modal(box, [{ text: "再来一场", onclick: newGame }]);
  } else {
    modal(box, [{ text: "下一局", onclick: nextRound }]);
  }
}

async function nextRound() {
  const data = await send("/api/next", {});
  if (data) await handle(data);
}

function showWelcome() {
  const modelLabel = S.modelName ? `${S.modelBrand}（${S.modelName}）` : S.modelBrand;
  modal(`<h2>和 ${S.modelBrand} 打掼蛋</h2>
    <p>你坐在下方，<b>队友（上）</b>和两个<b>对手（左右）</b>都是同一个 <b>${modelLabel}</b> 模型（GuanZero 纯自博弈训练）。一整场从 2 打到 A，可以随时刷新页面继续。</p>
    <p><b>选牌</b>：点击或在牌上滑动选牌；<b>理牌</b>：选中几张牌后点「理牌」把它们放成一列，「还原」恢复自动排序；「同花顺」会帮你找同花顺。</p>
    <p><b>提示</b>按 Borel 认为最好的顺序给出可出的牌。红桃级牌（标「配」）是逢人配万能牌。</p>`,
    [{ text: "开始比赛", onclick: newGame }]);
}

function showHelp() {
  modal(`<h2>规则速览</h2>
    <p><b>人数</b>：4 人两队，对家是队友，两副牌 108 张，每人 27 张。</p>
    <p><b>级牌</b>：本局打几，几就是级牌，大小排在 A 之上、小王之下。红桃级牌是<b>逢人配</b>，可以当除大小王外的任何牌。</p>
    <p><b>牌型</b>：单张、对子、三张、三带二、顺子（5 张）、三连对、钢板（两个连续三张）、炸弹（4 张及以上同点）、同花顺、天王炸（四个王）。</p>
    <p><b>大小</b>：天王炸 > 6 张以上炸弹 > 同花顺 > 5 张炸 > 4 张炸 > 其他牌型（同牌型比大小）。</p>
    <p><b>升级</b>：头游和二游同队升 3 级，头游和三游升 2 级，头游和末游升 1 级。打过 A 赢得比赛。</p>
    <p><b>进贡</b>：上一局末游向头游进贡最大的牌（红桃级牌除外），头游还一张 10 以下的牌；双下要两人都进贡。手握两个大王可以抗贡。</p>`,
    [{ text: "知道了" }]);
}

async function newGame() {
  closeModal();
  try {
    S.busy = true;
    const data = await api("/api/new", {});
    S.busy = false;
    S.gameId = data.id;
    localStorage.setItem("gz-game", data.id);
    S.eventCount = 0;
    S.round = 0;
    S.log = [];
    await handle(data);
  } catch (e) {
    S.busy = false;
    toast(e.message, 3000);
  }
}

// ---------- input ----------
function setupHandInput() {
  const hand = $("hand");
  let dragging = false, mode = true, touched = new Set();
  const cardAt = (x, y) => {
    const el = document.elementFromPoint(x, y);
    return el && el.closest ? el.closest(".card[data-uid]") : null;
  };
  const apply = (el) => {
    if (!el) return;
    const uid = Number(el.dataset.uid);
    if (touched.has(uid)) return;
    touched.add(uid);
    if (mode) S.selected.add(uid); else S.selected.delete(uid);
    el.classList.toggle("sel", mode);
  };
  hand.addEventListener("pointerdown", (e) => {
    const el = cardAt(e.clientX, e.clientY);
    if (!el) return;
    e.preventDefault();
    dragging = true;
    touched = new Set();
    mode = !S.selected.has(Number(el.dataset.uid));
    apply(el);
  });
  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    apply(cardAt(e.clientX, e.clientY));
  });
  window.addEventListener("pointerup", () => {
    if (dragging && S.showInsight) renderSubject();
    dragging = false;
  });
  hand.addEventListener("dblclick", (e) => {
    const el = e.target.closest(".card[data-uid]");
    if (!el) return;
    const col = el.parentElement;
    col.querySelectorAll(".card").forEach((c) => S.selected.add(Number(c.dataset.uid)));
    renderHand();
  });
  $("table").addEventListener("click", () => { if (S.selected.size) { S.selected.clear(); renderHand(); } });
}

function setup() {
  $("btn-play").onclick = () => doPlay(null);
  $("btn-pass").onclick = doPass;
  $("btn-hint").onclick = doHint;
  $("btn-tribute").onclick = doTribute;
  $("btn-group").onclick = doGroup;
  $("btn-reset").onclick = doReset;
  $("btn-sf").onclick = doSF;
  $("btn-clear").onclick = () => { S.selected.clear(); renderHand(); };
  $("btn-help").onclick = showHelp;
  $("btn-new").onclick = () => modal("<h2>开始新比赛？</h2><p>当前比赛进度会丢失。</p>",
    [{ text: "取消", cls: "gray" }, { text: "开始新比赛", onclick: newGame }]);
  const toggleInsight = () => {
    S.showInsight = !S.showInsight;
    localStorage.setItem("gz-insight", S.showInsight ? "1" : "0");
    refreshInsight();
  };
  $("btn-ai").onclick = toggleInsight;
  $("btn-counter").onclick = () => {
    S.showCounter = !S.showCounter;
    localStorage.setItem("gz-counter", S.showCounter ? "1" : "0");
    renderCounter();
  };
  $("btn-log").onclick = () => { $("log-panel").classList.toggle("hidden"); renderLog(); };
  document.querySelectorAll("[data-close]").forEach((b) => {
    b.onclick = () => $(b.dataset.close).classList.add("hidden");
  });
  window.addEventListener("keydown", (e) => {
    if (!$("modal").classList.contains("hidden")) return;
    if (e.key === "Enter") $("btn-play").classList.contains("hidden") ? $("btn-tribute").click() : $("btn-play").click();
    else if (e.key === " ") { e.preventDefault(); $("btn-pass").click(); }
    else if (e.key === "h" || e.key === "H") $("btn-hint").click();
    else if (e.key === "v" || e.key === "V") toggleInsight();
  });
  window.addEventListener("resize", () => S.view && renderHand());
  setupHandInput();
}

async function boot() {
  setup();
  renderCounter();
  renderInsight();
  try {
    const infoRes = await fetch("/api/info");
    if (infoRes.ok) applyBrand(await infoRes.json());
  } catch (e) {}
  const saved = localStorage.getItem("gz-game");
  if (saved) {
    try {
      S.gameId = saved;
      const data = await api("/api/state", { id: saved, since: 1e9 });
      applyBrand(data);
      S.eventCount = data.event_count;
      renderSnapshot(data);
      refreshInsight();
      if (data.result && (data.phase === PHASE_ROUND_END || data.match_over)) showResult(data);
      toast("已恢复上次的比赛", 1500);
      return;
    } catch (e) {
      localStorage.removeItem("gz-game");
      S.gameId = null;
    }
  }
  showWelcome();
}

boot();
