"use strict";

// Card ids follow the engine: id = rank * 4 + suit for 0..51 (rank 0 = "2",
// 12 = "A"; suit 0..3 = spade, heart, club, diamond), 52 = small joker,
// 53 = big joker. The heart of the level rank is the wild card (逢人配).
const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
const SUITS = ["♠", "♥", "♣", "♦"];
const HUMAN = 0;
const PHASE_PLAY = 3, PHASE_ROUND_END = 4;

const $ = (id) => document.getElementById(id);
const SPEED = /[?&]fast\b/.test(location.search) ? 0.02 : 1;   // ?fast for testing
const sleep = (ms) => new Promise((r) => setTimeout(r, ms * SPEED));

// ---------- language ----------
// The server speaks Chinese (play-type labels and error messages); English
// pages translate those strings here, so the server stays unchanged.
const STR = {
  zh: {
    seats: ["你", "下家", "队友", "上家"],
    seatsOf: ["你", "下家", "队友", "上家"],
    out: ["", "头游", "二游", "三游", "末游"],
    playing: "打", us: "我方", them: "对方", round: (n) => `第 ${n} 局`,
    counter: "记牌器", counterTip: "其他三家还没出的牌",
    counterBoxTip: "其他三家手里还剩的牌（不含你的手牌）",
    aiView: "Borel 视角", aiTip: "显示 Borel 的判断：其他三家的手牌、胜率、下一墩谁先出（快捷键 V）",
    log: "记录", rules: "规则", newMatch: "新比赛", close: "关闭", logTitle: "出牌记录",
    practiceMode: "普通对局", blindMode: "返回盲测", startTrial: "开始盲测", startPractice: "开始普通对局",
    practiceBody: "你坐下方，和三位 Borel 从 2 打到 A。可以用提示、查看 AI 猜牌。普通对局不保存评测牌谱。",
    trialTitle: "和 Borel 打掼蛋",
    trialBody: "你坐下方，队友固定。每场随机抽一组 AI 对手，从 2 打到 A。对手版本保密，本场没有提示。",
    trialSave: "保存本场牌局供评测和复盘",
    trialNote: "取消勾选即可不保存。手牌、出牌和标记仅用于评测和复盘，不用于训练。随机编号会关联本浏览器保存的牌局。",
    markHelp: "点 ? 标记看不懂的一手，再点取消。", mark: "这手牌我看不懂", unmark: "取消标记",
    dealing: "正在发牌…", retry: "重试",
    avPartner: "友", avLeft: "上", avRight: "下",
    seatPartner: "队友", seatLeft: "上家", seatRight: "下家", cards: "张",
    aiHead: "Borel 在你的位置会怎么出", aiSub: "点一行选中那些牌",
    pass: "不出", hint: "提示", play: "出牌", tribute: "进贡", back: "还贡",
    group: "理牌", sf: "同花顺", reset: "还原", clear: "取消选择",
    noServer: "服务器无响应", synced: "牌桌已更新，请按当前牌面重新选择",
    matchOver: "比赛结束", roundOver: "本局结束",
    thinking: (who) => `${who}思考中…`, waiting: (who) => `等待${who}…`,
    yourTurn: "轮到你出牌", yourLead: "轮到你出牌（你先出）",
    pickTribute: "请选择高亮的牌进贡", pickBack: "请选择高亮的牌还贡",
    roundStart: (r, lv, a, b) => `第 ${r} 局 · 打 ${lv}（我方 ${a} / 对方 ${b}）`,
    roundToast: (r, lv) => `第 ${r} 局 · 打 ${lv}`,
    antiLog: (who) => `抗贡 · 大王在${who}手中`,
    gives: (from, verb, card, to) => `${from} ${verb} ${card} 给 ${to}`,
    forcedPass: "要不起", passed: "不出",
    saidPass: (who, forced) => `${who}：${forced ? "要不起" : "不出"}`,
    saidPlay: (who, type, cards) => `${who}：${type} ${cards}`,
    wentOut: (who, place) => `${who} ${place}！`,
    pickFirst: "请先选牌", pickOne: "请选择一张牌",
    noBeat: "没有能大过的牌，只能不出", hintMore: "，再点提示换下一种",
    wildOf: (n) => `其中红桃（配）${n} 张`, wildShort: (n) => `配${n}`, wildTag: "配",
    bigJoker: "大王", smallJoker: "小王", jkBig: "大", jkSmall: "小",
    guessOf: (who) => `Borel 猜${who}的牌`, allOut: "已出完", updatesOnTurn: "轮到你出牌时更新",
    conf: (card, p) => `${card}：把握 ${p}%`,
    expectHits: (k, n) => `预计猜中约 ${k}/${n} 张 · 绿色越满越有把握`,
    reviewHits: (k, n, avg) => `整局平均猜中 ${avg}% · 你最后一次出牌时猜中 ${k}/${n} 张`,
    reviewMiss: "划掉的是猜错的牌",
    reviewLine: (parts, avg) => `Borel 猜牌：${parts}。整局平均猜中 ${avg}%。`,
    reviewPart: (who, k, n) => `${who} ${k}/${n}`,
    aiIdleTitle: "Borel 视角", aiIdle: "轮到你出牌时，这里显示模型在你位置上的判断。",
    yourCards: "你选的牌", notLegal: "这几张不是一手合法的牌",
    yourPick: "你选的", borelPick: "Borel 首选", borelProb: (p) => `Borel 选它 ${p}`,
    nextTrick: (who, p) => `出完后下一墩：<b>${who}先出 ${p}</b>`, roundEnds: (p) => ` · 本局结束 ${p}`,
    leadsNext: (p) => `下墩先出 ${p}`, youLeadNext: (p) => `你下墩先出 ${p}`,
    usFirst: "我方已拿头游", themFirst: "对方已拿头游", winRate: (p) => `我方胜率 <b>${p}</b>`,
    expect: (v) => `预计 ${v} 级`,
    aiListIdle: "轮到你出牌时，这里列出 Borel 在你这个位置上出每一手牌的概率。",
    rest: (n, p) => `其余 ${n} 种合计 ${p}%`, borelPasses: "Borel 认为可以不出：点「不出」",
    noSF: "手里没有同花顺",
    sfToast: (i, n, wild) => `同花顺 ${i}/${n}${wild ? "（用了逢人配）" : ""}，可点「理牌」放到一起`,
    groupFirst: "先选中要放在一起的牌",
    readingTitle: "这手牌有几种出法", readingBody: "你用到了逢人配，请选择要出的牌型：", cancel: "取消",
    matchWon: "比赛结束：你们赢了！", matchLost: "比赛结束：Borel 对手赢了",
    roundWon: (g) => `本局我方胜，升 ${g} 级`, roundLost: (g) => `本局对方胜，升 ${g} 级`,
    teamOf: (us) => (us ? "我方" : "对方"),
    levelsLine: (a, b) => `级数：我方 ${a}，对方 ${b}。`,
    again: "再来一场", nextRound: "下一局", seeReads: "看 Borel 猜得怎样", backResult: "回到结算",
    welcomeTitle: (b) => `和 ${b} 打一场掼蛋`,
    welcome: (m) => `<p>你坐在下方。<b>队友（上）</b>和两个<b>对手（左右）</b>都是同一个 <b>${m}</b>：它从随机出牌开始，只靠自己跟自己对打学会了掼蛋。一整场从 2 打到 A，可以随时刷新页面继续。</p>
      <p><b>选牌</b>：点击或在牌上滑动；<b>理牌</b>：选中几张后点「理牌」放成一列，「还原」恢复自动排序；「同花顺」帮你找同花顺。</p>
      <p><b>提示</b>按 Borel 认为最好的顺序给出可出的牌；打开 <b>Borel 视角</b>，能看到它猜的每家手牌（绿色越满越有把握）、胜率和它在你位置上会怎么出；一局结束后，它会标出哪些牌猜对、哪些猜错。红桃级牌（标「配」）是逢人配万能牌。</p>`,
    start: "开始比赛",
    helpTitle: "规则速览",
    help: `<p><b>人数</b>：4 人两队，对家是队友，两副牌 108 张，每人 27 张。</p>
      <p><b>级牌</b>：本局打几，几就是级牌，大小排在 A 之上、小王之下。红桃级牌是<b>逢人配</b>，可以当除大小王外的任何牌。</p>
      <p><b>牌型</b>：单张、对子、三张、三带二、顺子（5 张）、三连对、钢板（两个连续三张）、炸弹（4 张及以上同点）、同花顺、天王炸（四个王）。</p>
      <p><b>大小</b>：天王炸 > 6 张以上炸弹 > 同花顺 > 5 张炸 > 4 张炸 > 其他牌型（同牌型比大小）。</p>
      <p><b>升级</b>：头游和二游同队升 3 级，头游和三游升 2 级，头游和末游升 1 级。轮到我方打 A 时，我方拿头游且队友不是末游，才算过 A。</p>
      <p><b>进贡</b>：上一局末游向头游进贡最大的牌（红桃级牌除外），还贡选 2 至 10 的非级牌（含 10），没有就还最小的牌。双下时两人都进贡。进贡方合计有两个大王就抗贡。</p>`,
    gotIt: "知道了",
    newTitle: "开始新比赛？", newBody: "当前比赛进度会丢失。",
    restored: "已恢复上次的比赛",
    title: (b) => `${b} · 掼蛋`,
  },
  en: {
    seats: ["You", "Right", "Partner", "Left"],
    seatsOf: ["your", "Right's", "Partner's", "Left's"],
    out: ["", "1st out", "2nd out", "3rd out", "Last"],
    playing: "Level", us: "Us", them: "Them", round: (n) => `Round ${n}`,
    counter: "Tracker", counterTip: "Cards the other three players still hold",
    counterBoxTip: "Cards still in the other three hands (yours excluded)",
    aiView: "Borel view", aiTip: "Show what Borel thinks: the other hands, the win chance, who leads next (key V)",
    log: "Log", rules: "Rules", newMatch: "New match", close: "Close", logTitle: "Play log",
    practiceMode: "Practice", blindMode: "Back to trial", startTrial: "Start blind trial", startPractice: "Start practice",
    practiceBody: "Play from 2 through A with three Borel players. Hints and Borel view are available. No evaluation replay is saved.",
    trialTitle: "Play Guandan with Borel",
    trialBody: "Keep the same AI partner and face a randomly chosen AI pair from 2 through A. Model names and hints stay hidden.",
    trialSave: "Save this match for evaluation and review",
    trialNote: "Uncheck to play without saving. Hands, moves and flags are for evaluation and review only, never training. A random ID links saved matches in this browser.",
    markHelp: "Tap ? to flag a puzzling move. Tap again to undo.", mark: "I don't understand this play", unmark: "Remove flag",
    dealing: "Dealing…", retry: "Retry",
    avPartner: "P", avLeft: "L", avRight: "R",
    seatPartner: "Partner", seatLeft: "Left", seatRight: "Right", cards: "cards",
    aiHead: "How Borel would play your hand", aiSub: "tap a row to select it",
    pass: "Pass", hint: "Hint", play: "Play", tribute: "Tribute", back: "Return",
    group: "Group", sf: "Str. flush", reset: "Reset", clear: "Deselect",
    noServer: "No response from the server", synced: "Table updated. Choose again for this turn.",
    matchOver: "Match over", roundOver: "Round over",
    thinking: (who) => `${who} is thinking…`, waiting: (who) => `Waiting for ${who}…`,
    yourTurn: "Your turn", yourLead: "Your turn. You lead.",
    pickTribute: "Choose a highlighted card to give", pickBack: "Choose a highlighted card to return",
    roundStart: (r, lv, a, b) => `Round ${r} · level ${lv} (us ${a} / them ${b})`,
    roundToast: (r, lv) => `Round ${r} · level ${lv}`,
    antiLog: (who) => `Tribute resisted · big jokers held by ${who}`,
    gives: (from, verb, card, to) => `${from} ${verb} ${card} to ${to}`,
    forcedPass: "Can't beat", passed: "Pass",
    saidPass: (who, forced) => `${who}: ${forced ? "can't beat" : "pass"}`,
    saidPlay: (who, type, cards) => `${who}: ${type} ${cards}`,
    wentOut: (who, place) => `${who}: ${place}!`,
    pickFirst: "Select some cards first", pickOne: "Select exactly one card",
    noBeat: "Nothing beats it; you have to pass", hintMore: ". Press Hint again for the next.",
    wildOf: (n) => `${n} of them wild hearts`, wildShort: (n) => `W${n}`, wildTag: "W",
    bigJoker: "Big joker", smallJoker: "Small joker", jkBig: "B", jkSmall: "S",
    guessOf: (who) => `Borel's read of ${who} hand`, allOut: "Out", updatesOnTurn: "Updates on your turn",
    conf: (card, p) => `${card}: ${p}% sure`,
    expectHits: (k, n) => `Expects about ${k} of ${n} right · more green = surer`,
    reviewHits: (k, n, avg) => `${avg}% right over the round · ${k} of ${n} at your last play`,
    reviewMiss: "Struck-through cards were wrong",
    reviewLine: (parts, avg) => `Borel's reads: ${parts}. Over the round it got ${avg}% of cards right.`,
    reviewPart: (who, k, n) => `${who} ${k}/${n}`,
    aiIdleTitle: "Borel view", aiIdle: "On your turn, this shows what the model would think in your seat.",
    yourCards: "Your selection", notLegal: "These cards are not a legal play",
    yourPick: "Your pick", borelPick: "Borel's choice", borelProb: (p) => `Borel plays it ${p}`,
    nextTrick: (who, p) => `Next trick: <b>${who} lead${who === "You" ? "" : "s"} ${p}</b>`, roundEnds: (p) => ` · round ends ${p}`,
    leadsNext: (p) => `leads next ${p}`, youLeadNext: (p) => `you lead next ${p}`,
    usFirst: "We went out first", themFirst: "They went out first", winRate: (p) => `Win chance <b>${p}</b>`,
    expect: (v) => `expect ${v} levels`,
    aiListIdle: "On your turn, this lists how likely Borel is to make each play from your seat.",
    rest: (n, p) => `${n} others, ${p}% together`, borelPasses: "Borel would pass here: press Pass",
    noSF: "No straight flush in hand",
    sfToast: (i, n, wild) => `Straight flush ${i}/${n}${wild ? " (uses a wild)" : ""}; Group keeps it together`,
    groupFirst: "Select the cards to group first",
    readingTitle: "These cards can be read several ways", readingBody: "You used a wild card. Which play do you mean?", cancel: "Cancel",
    matchWon: "Match over: you won!", matchLost: "Match over: the Borel pair won",
    roundWon: (g) => `We win the round, up ${g} level${g > 1 ? "s" : ""}`, roundLost: (g) => `They win the round, up ${g} level${g > 1 ? "s" : ""}`,
    teamOf: (us) => (us ? "us" : "them"),
    levelsLine: (a, b) => `Levels: us ${a}, them ${b}.`,
    again: "Play again", nextRound: "Next round", seeReads: "See Borel's reads", backResult: "Back to results",
    welcomeTitle: (b) => `A match of Guandan against ${b}`,
    welcome: (m) => `<p>You sit at the bottom. Your <b>partner (top)</b> and both <b>opponents (left and right)</b> are the same <b>${m}</b>, which learned Guandan from random play purely by playing itself. A match runs from level 2 to A; refresh any time to continue.</p>
      <p><b>Select</b> by tapping or swiping across cards. <b>Group</b> puts the selection into its own column, <b>Reset</b> restores the order, <b>Str. flush</b> finds straight flushes.</p>
      <p><b>Hint</b> cycles legal plays in Borel's order of preference. Turn on <b>Borel view</b> to see the hands it believes each player holds (more green means higher confidence), your team's chance to win the round and how it would play your cards; when the round ends it marks which of its guesses were right. The heart of the level rank (marked W) is wild.</p>`,
    start: "Start the match",
    helpTitle: "The rules in brief",
    help: `<p><b>Players</b>: four, in two teams; partners sit opposite. Two decks, 108 cards, 27 each.</p>
      <p><b>Level rank</b>: the rank your team is playing for ranks above A and below the jokers. The heart of that rank is <b>wild</b> and can stand for any card except a joker.</p>
      <p><b>Plays</b>: single, pair, trips, full house, straight (5 cards), tube (three consecutive pairs), plate (two consecutive trips), bomb (4+ of a rank), straight flush, joker bomb (all four jokers).</p>
      <p><b>Order</b>: joker bomb > bombs of 6+ > straight flush > 5-card bomb > 4-card bomb > everything else (same type only).</p>
      <p><b>Levels</b>: if your team finishes 1st and 2nd you go up 3 levels, 1st and 3rd up 2, 1st and last up 1. To win the match, your team must own the A round, finish first and avoid finishing last.</p>
      <p><b>Tribute</b>: the last player out gives their highest card (not a wild) to the winner, who returns a non-level 2 through 10 or, if unavailable, a lowest card. If teammates finish last and next to last, both pay. No tribute is due if the payer or payers together hold both big jokers.</p>`,
    gotIt: "Got it",
    newTitle: "Start a new match?", newBody: "The current match will be lost.",
    restored: "Resumed your last match",
    title: (b) => `${b} · Guandan`,
  },
};

function storeGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function storeSet(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
function storeDel(k) { try { localStorage.removeItem(k); } catch (e) {} }

const urlLang = (location.search.match(/[?&]lang=(zh|en)\b/) || [])[1];
let LANG = urlLang || storeGet("gz-lang") || (/^zh/i.test(navigator.language || "") ? "zh" : "en");
const T = () => STR[LANG];
const tr = (key, ...args) => { const v = T()[key]; return typeof v === "function" ? v(...args) : v; };

// Play-type labels arrive from the server in Chinese.
const TYPE_EN = [
  [/天王炸/g, "Joker bomb"], [/同花顺/g, "Straight flush"], [/三带二（三张 (\w+)）/g, "Full house ($1s)"],
  [/三带二/g, "Full house"], [/三连对/g, "Tube"], [/钢板/g, "Plate"], [/顺子/g, "Straight"],
  [/(\d+)炸/g, "$1-bomb"], [/炸弹/g, "Bomb"], [/三张/g, "Trips"], [/对子/g, "Pair"], [/单张/g, "Single"], [/不出/g, "Pass"],
];
function trType(s) {
  if (!s || LANG === "zh") return s || "";
  return TYPE_EN.reduce((acc, [re, rep]) => acc.replace(re, rep), s);
}
const ERR_EN = {
  "请刷新牌桌后重试": "Refresh the table and try again.",
  "你没有这些牌": "You don't hold those cards", "还没轮到你": "It's not your turn", "你必须出牌": "You have to play",
  "请选择一张牌": "Select exactly one card", "这张牌不能用来进贡/还贡": "That card can't be given",
  "请从可还贡的牌中选择一张": "Choose an eligible card to return",
  "请求过于频繁，请稍后再试": "Too many requests. Please wait a moment.",
  "牌桌已满，请稍后再试": "All tables are busy. Please try again shortly.",
  "这手牌不能这样出": "Those cards are not a legal play", "请选择有效的报法": "Pick one of the listed plays",
  "对局不存在（服务器可能重启过），请开新局": "This match is no longer available. Start a new one.",
};
const trErr = (msg) => (LANG === "en" && ERR_EN[msg]) || msg;

function applyStatic() {
  document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = tr(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = tr(el.dataset.i18nTitle); });
  $("btn-lang").textContent = LANG === "zh" ? "EN" : "中";
  $("me-badge").dataset.seat = T().seats[0];
  document.title = tr("title", S.modelBrand);
}

function setLang(lang) {
  LANG = lang;
  storeSet("gz-lang", lang);
  applyStatic();
  renderLadder();
  if (S.view) {
    renderSnapshot(S.view);
  } else {
    renderCounter();
    renderInsight();
  }
  if (!$("modal").classList.contains("hidden") && S.modalRender) S.modalRender();
}

const S = {
  combined: false,
  limited: false,
  trial: false,
  gameId: null,
  eventCount: 0,
  view: null,
  round: 0,
  level: 0,
  levels: ["2", "2"],
  hand: [],            // [{uid, id}]
  groups: [],          // custom columns: [[uid...]]
  selected: new Set(),
  fresh: new Set(),    // uids received by tribute this round
  nextUid: 1,
  busy: false,
  dealing: false,
  preferredType: null, hints: null, hintIdx: -1, hintKey: -1,
  sfIdx: -1,
  log: [],             // [{fn, args, cls}] rendered in the current language
  played: new Array(54).fill(0),   // cards played this round, every seat
  snaps: [], review: null,          // Borel view guesses this round, scored at round end
  insight: null, insightKey: -1,   // model view from this seat at the last decision
  since: { 1: [], 2: [], 3: [] },  // cards each seat played after that view
  modelBrand: "Borel",
  modelName: "",
  modalRender: null,
};

function applyBrand(data) {
  if (!data) return;
  if (S.trial && !data.trial) S.showInsight = storeGet("gz-insight") === "1";
  S.trial = !!data.trial;
  if (S.trial) S.showInsight = false;
  $("btn-ai").classList.toggle("hidden", S.trial);
  document.body.classList.toggle("trial", S.trial);
  if (data.model_brand) S.modelBrand = data.model_brand;
  S.modelName = data.model || "";
  $("brand-tier").textContent = S.modelBrand.replace(/^Borel\s*1?\s*/i, "");
  $("brand").title = S.modelName ? `${S.modelBrand} (${S.modelName})` : S.modelBrand;
  document.title = tr("title", S.modelBrand);
}

// ---------- card helpers ----------
const rankOf = (id) => (id >= 52 ? -1 : id >> 2);
const suitOf = (id) => id & 3;
const isWild = (id) => id < 52 && rankOf(id) === S.level && suitOf(id) === 1;
function power(id) {
  if (id === 53) return 16;
  if (id === 52) return 15;
  return rankOf(id) === S.level ? 13 : rankOf(id);
}
function cardName(id) {
  if (id === 53) return tr("bigJoker");
  if (id === 52) return tr("smallJoker");
  return SUITS[suitOf(id)] + RANKS[rankOf(id)];
}

function cardEl(id) {
  const el = document.createElement("div");
  el.className = "card";
  if (id >= 52) {
    el.classList.add("joker");
    el.dataset.joker = tr(id === 53 ? "jkBig" : "jkSmall");
    if (id === 53) el.classList.add("red");
    el.innerHTML = `<span class="rk">JOKER</span><svg class="big ring" viewBox="0 0 40 40" aria-hidden="true"><path d="M33.5 13.2C30.9 7.6 25.6 4.4 19.6 4.6 11 4.9 4.4 12.1 4.7 20.6c.3 8.4 7.4 14.9 15.8 14.7 8.5-.3 15.1-7.4 14.8-15.9-.1-3.3-1.2-6.3-3-8.8-1.4-1.9-3.3-3.4-5.4-4.4"/></svg>`;
    return el;
  }
  const s = suitOf(id);
  if (RANKS[rankOf(id)] === "10") el.classList.add("ten");
  if (s === 1 || s === 3) el.classList.add("red");
  if (rankOf(id) === S.level) el.classList.add("level");
  el.innerHTML = `<span class="corner"><span class="rk">${RANKS[rankOf(id)]}</span><span class="st">${SUITS[s]}</span></span><span class="big">${SUITS[s]}</span>`;
  if (isWild(id)) {
    el.classList.add("wild");
    el.querySelector(".corner").insertAdjacentHTML("beforeend", `<span class="wild-tag">${tr("wildTag")}</span>`);
  }
  return el;
}

function miniRow(ids) {
  const row = document.createElement("div");
  row.className = "mini-row";
  ids.forEach((id, i) => { const c = cardEl(id); c.style.setProperty("--i", i); row.appendChild(c); });
  return row;
}

// ---------- network ----------
async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({ error: tr("noServer") }));
  if (res.status === 409 && data.stale) return data;
  if (data.lost && body.id === S.gameId) {
    if (storeGet("gz-game") === body.id) storeDel("gz-game");
    S.gameId = null;
  }
  if (!res.ok || data.error) throw new Error(trErr(data.error) || `HTTP ${res.status}`);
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
    S.dealing = true;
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
// Preserve room for the trick and controls even with a tall stack or two rows.
function phoneStep(height, depth, rows, cardHeight) {
  const budget = Math.floor((height - 406) / rows) - cardHeight - 12;
  return Math.max(17, Math.min(30, Math.floor(budget / Math.max(1, depth - 1))));
}

function fitHand(ncols, depth) {
  const wrap = $("hand-wrap");
  const style = getComputedStyle(wrap);
  const avail = Math.max(1, wrap.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 2);
  const small = window.innerWidth <= 760 || window.innerHeight <= 560;
  const maxW = window.innerHeight < 360 ? 34 : window.innerHeight <= 560 ? 40 : small ? 50 : 70;
  const gap = small ? 3 : 10;
  const portrait = window.innerWidth <= 660 && window.innerHeight >= window.innerWidth;
  const minColumn = portrait ? 18 : 19;
  const rows = Math.max(1, Math.ceil((ncols * minColumn + S.groups.length * gap + 10) / avail));
  const count = Math.max(1, Math.ceil(ncols / rows));
  const width = avail - Math.min(S.groups.length, count) * gap;
  const w = Math.max(28, Math.min(maxW, Math.floor(width / (count * 0.86 + 0.14))));
  const overlap = Math.max(0, Math.ceil((w * count - width) / Math.max(1, count - 1)));
  const hand = $("hand");
  hand.style.setProperty("--overlap", overlap + "px");
  hand.style.setProperty("--exposed", (w - overlap) + "px");
  hand.style.setProperty("--group-gap", gap + "px");
  hand.style.setProperty("--card-w", w + "px");
  hand.style.setProperty("--card-h", Math.round(w * 1.41) + "px");
  hand.style.fontSize = Math.max(9, Math.round(w * 0.24)) + "px";
  const h = Math.round(w * 1.41);
  let step = Math.round(w * (small ? 0.42 : 0.38));
  if (portrait) {
    const appStyle = getComputedStyle($("app"));
    const usable = $("app").clientHeight - parseFloat(appStyle.paddingTop) - parseFloat(appStyle.paddingBottom);
    step = phoneStep(usable, depth, rows, h);
  }
  return { w, h, step };
}

function renderHand() {
  const cols = [];
  for (const col of columns()) {
    // Keep even a hand grouped into a single column within reach.
    const limit = window.innerHeight < 360 ? 4 : window.innerHeight <= 560 ? 5 : 7;
    for (let i = 0; i < col.cards.length; i += limit) {
      cols.push({ cards: col.cards.slice(i, i + limit), custom: col.custom && i + limit >= col.cards.length });
    }
  }
  const { h, step } = fitHand(cols.length, Math.max(1, ...cols.map(c => c.cards.length)));
  const hand = $("hand");
  hand.innerHTML = "";
  hand.classList.toggle("deal", S.dealing);
  cols.forEach((col, ci) => {
    const el = document.createElement("div");
    el.className = "col" + (col.custom ? " custom" : "");
    el.style.height = h + (col.cards.length - 1) * step + "px";
    col.cards.forEach((c, i) => {
      const ce = cardEl(c.id);
      ce.style.top = i * step + "px";
      ce.style.zIndex = i + 1;
      ce.style.setProperty("--d", ci + i * 2);
      ce.dataset.uid = c.uid;
      const choices = S.view?.pending?.choices;
      if (choices) ce.classList.add(choices.includes(c.id) ? "eligible" : "ineligible");
      if (S.selected.has(c.uid)) ce.classList.add("sel");
      if (S.fresh.has(c.uid)) ce.classList.add("new");
      el.appendChild(ce);
    });
    hand.appendChild(el);
  });
  if (S.dealing) setTimeout(() => { S.dealing = false; $("hand").classList.remove("deal"); }, 1200 * Math.max(SPEED, 0.2));
  if (S.showInsight) renderSubject();
}

const isBomb = (type) => /炸|同花顺|天王/.test(type || "");

function setZone(seat, entry, fresh) {
  const z = $("zone-" + seat);
  z.innerHTML = "";
  z.classList.remove("fresh", "bomb");
  if (!entry) return;
  if (entry.pass) {
    z.innerHTML = `<div class="zone-pass">${entry.forced ? tr("forcedPass") : tr("passed")}</div>`;
  } else {
    const label = document.createElement("div");
    label.className = "zone-label" + (isBomb(entry.type) ? " bomb" : "");
    label.textContent = trType(entry.type);
    z.appendChild(label);
    z.appendChild(miniRow(entry.cards));
  }
  if (fresh) {
    void z.offsetWidth;
    z.classList.add("fresh");
    if (isBomb(entry.type)) z.classList.add("bomb");
  }
}

function setCount(seat, n) {
  if (seat === HUMAN) return;
  const el = $("count-" + seat);
  el.textContent = n <= 10 ? n : "";
  el.nextElementSibling.classList.toggle("hidden", n > 10);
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

function renderLadder() {
  const box = $("ladder");
  const now = S.level;
  const row = (team, at, cls) => `<tr class="${cls}"><th>${team}</th>` + RANKS.map((r, i) =>
    `<td class="${i < at ? "past" : i === at ? "here" : ""}${i === now ? " now" : ""}"></td>`).join("") + "</tr>";
  box.innerHTML = `<tr><th></th>${RANKS.map((r, i) => `<td class="rk${i === now ? " now" : ""}">${r}</td>`).join("")}</tr>` +
    row(tr("us"), RANKS.indexOf(S.levels[0]), "us") + row(tr("them"), RANKS.indexOf(S.levels[1]), "them");
}

function renderLevels(v) {
  S.level = RANKS.indexOf(v.level);
  S.levels = v.levels;
  $("lvl-now").textContent = v.level;
  $("lvl-us").textContent = v.levels[0];
  $("lvl-them").textContent = v.levels[1];
  $("round-no").textContent = tr("round", v.round);
  renderLadder();
}

function renderSnapshot(v) {
  S.view = v;
  renderLevels(v);
  syncHand(v.hand, v.round);
  if (v.played) S.played = v.played.slice();
  for (const s of [1, 2, 3]) setCount(s, v.counts[s]);
  for (let s = 0; s < 4; s++) {
    const pos = v.finished.indexOf(s);
    setBadge(s, pos >= 0 ? T().out[pos + 1] : "");
    setZone(s, v.trick[String(s)], false);
  }
  renderHand();
  renderControls();
  renderCounter();
  renderInsight();
  renderLogIfOpen();
}

function renderControls() {
  const v = S.view;
  const p = v && v.pending;
  const myTurn = !!p && !S.busy;
  $("btn-new").disabled = S.busy;
  $("btn-pass").classList.toggle("hidden", !(p && p.kind === "play"));
  $("btn-hint").classList.toggle("hidden", S.trial || !(p && (p.kind === "play" || p.model_hint)));
  $("btn-play").classList.toggle("hidden", !(p && p.kind === "play"));
  $("btn-tribute").classList.toggle("hidden", !(p && p.kind !== "play"));
  $("btn-result").classList.toggle("hidden", !S.reviewing);
  $("btn-pass").disabled = !myTurn || !p.can_pass;
  $("btn-hint").disabled = !myTurn;
  $("btn-play").disabled = !myTurn;
  $("btn-tribute").disabled = !myTurn;
  const seats = T().seats;
  let text = "";
  let mine = false;
  if (!v) text = S.busy ? tr("dealing") : "";
  else if (v.match_over) text = tr("matchOver");
  else if (v.phase === PHASE_ROUND_END) text = tr("roundOver");
  else if (S.busy) text = v.to_move > 0 ? tr("thinking", seats[v.to_move]) : "";
  else if (p && p.kind === "play") { text = p.lead ? tr("yourLead") : tr("yourTurn"); mine = true; }
  else if (p && p.kind === "tribute") { text = tr("pickTribute"); $("btn-tribute").textContent = tr("tribute"); mine = true; }
  else if (p && p.kind === "back") { text = tr("pickBack"); $("btn-tribute").textContent = tr("back"); mine = true; }
  else if (v.to_move > 0) text = tr("waiting", seats[v.to_move]);
  $("prompt").textContent = text;
  $("prompt").classList.toggle("mine", mine);
  setTurn(v && !v.pending && v.phase !== PHASE_ROUND_END ? v.to_move : -1);
}

// ---------- events ----------
// Log lines are stored as message builders so a language switch re-renders them.
function logLine(fn, cls, event) {
  S.log.push({ fn, cls, event });
  if (S.log.length > 600) S.log.splice(0, S.log.length - 600);
  renderLogIfOpen();
}
function renderLogIfOpen() { if (!$("log-panel").classList.contains("hidden")) renderLog(); }
function renderLog() {
  const body = $("log-body");
  const marks = S.view?.marks;
  $("mark-help").classList.toggle("hidden", !marks);
  body.innerHTML = S.log.map((l) => {
    if (!marks || l.event == null) return `<div class="${l.cls || ""}">${l.fn()}</div>`;
    const saved = marks.includes(l.event);
    const title = tr(saved ? "unmark" : "mark");
    return `<div class="log-move"><span>${l.fn()}</span><button data-event="${l.event}" aria-pressed="${saved}" title="${title}" aria-label="${title}">${saved ? "✓" : "?"}</button></div>`;
  }).join("");
  body.scrollTop = body.scrollHeight;
}

async function markPlay(button) {
  if (!button || S.busy || S.marking || !S.view?.marks) return;
  const event = Number(button.dataset.event);
  const id = S.gameId, since = S.eventCount, marked = !S.view.marks.includes(event);
  S.marking = button.disabled = true;
  try {
    const data = await api("/api/mark", { id, since, event, marked });
    if (id !== S.gameId) return;
    if (data.stale && !S.busy && since === S.eventCount) return await resync(data);
    if (data.stale) return;
    S.view.marks = data.marks;
    button.setAttribute("aria-pressed", String(marked));
    button.title = tr(marked ? "unmark" : "mark");
    button.setAttribute("aria-label", button.title);
    button.textContent = marked ? "✓" : "?";
  } catch (e) {
    toast(e.message);
  } finally {
    S.marking = button.disabled = false;
  }
}

let toastTimer = null;
function toast(text, ms = 1800) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

function exchangeMessage(ev) {
  if (ev.kind === "anti_tribute") {
    const holders = [...new Set(ev.holders)].map((s) => T().seats[s]);
    return tr("antiLog", holders.join(LANG === "zh" ? "和" : " & "));
  }
  return tr("gives", T().seats[ev.from], tr(ev.kind === "tribute" ? "tribute" : "back"), cardName(ev.card), T().seats[ev.to]);
}

// Rebuild the same public log on refresh without replaying animations.
function recordEvent(ev, index) {
  if (ev.kind === "round_start") {
    logLine(() => tr("roundStart", ev.round, ev.level, ev.levels[0], ev.levels[1]), "round-sep");
  } else if (ev.kind === "play") {
    const who = () => T().seats[ev.seat];
    const cls = ev.seat === HUMAN ? "me" : "";
    const markable = ev.seat === HUMAN ? null : index;
    if (ev.pass) logLine(() => tr("saidPass", who(), ev.forced), cls, markable);
    else logLine(() => tr("saidPlay", who(), trType(ev.type), ev.cards.map(cardName).join(" ")), cls, markable);
    if (ev.out) logLine(() => tr("wentOut", who(), T().out[ev.out]));
  } else if (["tribute", "back", "anti_tribute"].includes(ev.kind)) {
    logLine(() => exchangeMessage(ev), ev.from === HUMAN || ev.to === HUMAN ? "me" : "");
  }
}

async function playEvents(events) {
  let index = S.eventCount - events.length;
  for (const ev of events) {
    recordEvent(ev, index++);
    if (ev.kind === "round_start") {
      for (let s = 0; s < 4; s++) { setZone(s, null); setBadge(s, ""); }
      [1, 2, 3].forEach((s) => setCount(s, 27));
      S.played.fill(0);
      S.insight = null; S.insightKey = -1;
      S.snaps = []; S.review = null;
      renderCounter();
      renderInsight();
      renderLevels({ ...S.view, ...ev });
      toast(tr("roundToast", ev.round, ev.level), 1400);
      await sleep(700);
    } else if (ev.kind === "anti_tribute") {
      toast(exchangeMessage(ev), 1800);
      await sleep(1200);
    } else if (ev.kind === "tribute" || ev.kind === "back") {
      $("center-msg").innerHTML = "";
      $("center-msg").append(exchangeMessage(ev), miniRow([ev.card]));
      await sleep(1300);
      $("center-msg").innerHTML = "";
    } else if (ev.kind === "play") {
      if (ev.new_trick) for (let s = 0; s < 4; s++) setZone(s, null);
      setZone(ev.seat, ev, true);
      setCount(ev.seat, ev.left);
      ev.cards.forEach((c) => { S.played[c]++; });
      if (ev.seat !== HUMAN && ev.cards.length) {
        S.since[ev.seat].push(...ev.cards);
        for (const snap of S.snaps) snap.after[ev.seat].push(...ev.cards);
      }
      renderCounter();
      if (ev.seat !== HUMAN) renderGuess(ev.seat, ev.left);
      if (ev.out) {
        setBadge(ev.seat, T().out[ev.out]);
        if (S.view && ev.out === 1) { S.view = { ...S.view, finished: [ev.seat] }; renderWin(); }
        toast(tr("wentOut", T().seats[ev.seat], T().out[ev.out]), 1400);
      }
      const next = (ev.seat + 1) % 4;
      setTurn(next === HUMAN ? -1 : next);
      if (ev.seat === HUMAN) await sleep(250);
      else await sleep(ev.forced ? 380 : ev.out ? 1200 : 850);
    } else if (ev.kind === "round_end") {
      S.review = scoreGuesses(ev.hands);
      [1, 2, 3].forEach((s) => renderGuess(s));
      await sleep(500);
    }
  }
}

async function handle(data) {
  S.busy = true;
  try {
    while (data.more) {
      // Start one request ahead. The event count also protects retries and
      // concurrent tabs against advancing the same decision twice.
      const body = { id: data.id, since: data.event_count };
      const next = api("/api/continue", body).catch(error => ({ error }));
      await showEvents(data);
      data = await next;
      if (data.error) {
        if (!S.gameId) showWelcome();
        else modal(() => ({ body: data.error.message, buttons: [
          { text: tr("retry"), onclick: () => location.reload() }
        ] }));
        return;
      }
    }
    await showEvents(data);
  } finally {
    S.busy = false;
    renderControls();
  }
  renderSnapshot(data);
  refreshInsight();
  if (data.result && (data.phase === PHASE_ROUND_END || data.match_over)) showResult(data);
}

async function showEvents(data) {
  applyBrand(data);
  const events = data.events || [];
  S.eventCount = data.event_count;
  S.hints = null;
  S.preferredType = null;
  S.reviewing = false;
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
  renderControls();
  await playEvents(events);
}

async function send(path, extra) {
  if (S.busy) return null;
  S.busy = true;
  renderControls();
  try {
    const data = await api(path, { id: S.gameId, since: S.eventCount, ...extra });
    if (data.stale) {
      await resync(data);
      return null;
    }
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

async function resync(data) {
  S.selected.clear();
  S.fresh.clear();
  closeModal();
  await handle(data);
  toast(tr("synced"), 2600);
}

// A read may finish after a play or even after a new match with the same event count.
async function decisionView(path) {
  const id = S.gameId, since = S.eventCount;
  const data = await api(path, { id, since });
  if (id !== S.gameId || data.id !== id || since !== S.eventCount || S.busy) return null;
  if (data.stale) {
    await resync(data);
    return null;
  }
  return data.event_count === since ? data : null;
}

// ---------- actions ----------
function selectedIds() {
  return S.hand.filter((c) => S.selected.has(c.uid)).map((c) => c.id);
}

async function doPlay(reading) {
  const cards = selectedIds();
  if (!cards.length) { toast(tr("pickFirst")); return; }
  const data = await send("/api/play", { cards, reading });
  if (!data) return;
  if (data.ok === false && data.choose) {
    S.view = data;
    renderControls();
    chooseReading(data.choose);
    return;
  }
  S.fresh.clear();
  await handle(data);
}

async function doPass() {
  const data = await send("/api/play", { cards: [] });
  if (!data) return;
  S.selected.clear();
  await handle(data);
}

async function doTribute() {
  const cards = selectedIds();
  if (cards.length !== 1) { toast(tr("pickOne")); return; }
  const data = await send("/api/play", { cards });
  if (!data) return;
  await handle(data);
}

async function loadHints() {
  if (!S.hints || S.hintKey !== S.eventCount) {
    const data = await decisionView("/api/hint");
    if (!data) return null;
    S.hints = data.hints;
    S.hintKey = data.event_count;
    S.hintIdx = -1;
  }
  return S.hints;
}

async function doHint() {
  if (S.trial || S.busy) return;
  let plays;
  try { plays = (await loadHints())?.filter((h) => !h.pass); } catch (e) { toast(e.message); return; }
  if (!plays) return;
  if (!plays.length) { toast(tr("noBeat")); return; }
  S.hintIdx = (S.hintIdx + 1) % plays.length;
  const hint = plays[S.hintIdx];
  selectIds(hint.cards, hint.type);
  toast(trType(hint.type) + (S.hintIdx === 0 ? tr("hintMore") : ""), 1600);
}

// ---------- card counter ----------
S.showCounter = storeGet("gz-counter") !== "0";

// Columns in hand order: big joker, small joker, the level rank, then A down to 2.
function counterRanks() {
  const ranks = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0].filter((r) => r !== S.level);
  return [{ label: tr("bigJoker"), short: tr("jkBig"), ids: [53] }, { label: tr("smallJoker"), short: tr("jkSmall"), ids: [52] },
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
    const jk = col.ids[0] >= 52;
    const cls = "cc" + (n === 0 ? " zero" : "") + (col.level ? " lvl" : "") + (jk ? " jk" : "");
    const tip = col.level ? ` title="${tr("wildOf", wild)}"` : jk ? ` title="${col.label}"` : "";
    const label = jk && LANG === "zh" ? col.label : jk ? col.short + "J" : col.label;
    return `<div class="${cls}"${tip}><span class="cl">${label}</span><span class="cn">${n}</span>${col.level && wild ? `<span class="cw">${tr("wildShort", wild)}</span>` : ""}</div>`;
  });
  box.innerHTML = cells.join("");
}

// ---------- Borel view (model predictions from this seat) ----------
// Every number comes from the same checkpoint sitting in your seat, at your
// latest play decision: its move probabilities, who it expects to lead the
// next trick after each play, its round win estimate and a projected hand for
// each other seat. Off by default so the table looks normal.
S.showInsight = storeGet("gz-insight") === "1";

function myPlayTurn() {
  const v = S.view;
  return !!(v && v.pending && v.pending.kind === "play" && !S.busy);
}

const pct = (p) => (p < 0.005 ? "<1%" : p > 0.995 && p < 1 ? ">99%" : Math.round(p * 100) + "%");

async function refreshInsight() {
  document.body.classList.toggle("insight-on", S.showInsight && !compactReads.matches);
  $("btn-ai").classList.toggle("on", S.showInsight);
  if (S.showInsight && myPlayTurn() && S.insightKey !== S.eventCount) {
    try {
      const data = await decisionView("/api/insight");
      if (!data || !S.showInsight || S.insightKey === data.event_count) return;
      S.insight = data.insight;
      S.insightKey = data.event_count;
      S.since = { 1: [], 2: [], 3: [] };
      if (data.insight && data.insight.hands) S.snaps.push({ guess: data.insight.hands, after: { 1: [], 2: [], 3: [] } });
    } catch (e) { toast(e.message); }
  }
  renderInsight();
}

function guessCard(id, conf) {
  const el = document.createElement("div");
  el.className = "gcard" + (id === 53 || (id < 52 && (suitOf(id) & 1)) ? " red" : "") + (isWild(id) ? " wild" : "");
  el.textContent = id === 53 ? tr("jkBig") : id === 52 ? tr("jkSmall") : RANKS[rankOf(id)] + SUITS[suitOf(id)];
  const percent = Math.round(conf * 1000) / 10;
  el.dataset.confidence = percent + "%";
  el.setAttribute("aria-label", tr("conf", cardName(id), percent));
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

// Once the hands are shown, score every Borel view guess of this round: the
// hand a seat held at that moment is its final hand plus what it played since.
function scoreGuesses(finalHands) {
  if (!S.snaps.length || !finalHands) return null;
  const out = {};
  let rate = 0, n = 0;
  for (const seat of [1, 2, 3]) {
    let last = null, seatRate = 0, seatN = 0;
    for (const snap of S.snaps) {
      const guess = snap.guess[String(seat)];
      if (!guess || !guess.length) continue;
      const pool = [...finalHands[seat], ...snap.after[seat]];
      const cards = guess.map(([id, conf]) => {
        const i = pool.indexOf(id);
        if (i >= 0) pool.splice(i, 1);
        return { id, conf, hit: i >= 0 };
      });
      const hits = cards.filter((c) => c.hit).length;
      rate += hits / cards.length; n++;
      seatRate += hits / cards.length; seatN++;
      last = { cards, hits };
    }
    if (last) out[seat] = { ...last, avg: Math.round((seatRate / seatN) * 100) };
  }
  return n ? { seats: out, avg: Math.round((rate / n) * 100) } : null;
}

function renderGuess(seat, count) {
  const box = $("guess-" + seat);
  if (!S.showInsight) { box.innerHTML = ""; return; }
  const rev = S.review && S.review.seats[seat];
  if (rev) {
    box.innerHTML = "";
    const head = document.createElement("div");
    head.className = "g-head";
    head.innerHTML = `<span>${tr("guessOf", T().seatsOf[seat])}</span>`;
    box.appendChild(head);
    box.appendChild(guessColumns(rev.cards));
    box.insertAdjacentHTML("beforeend", `<div class="g-foot review" title="${tr("reviewMiss")}">${tr("reviewHits", rev.hits, rev.cards.length, rev.avg)}</div>`);
    return;
  }
  if (count === undefined) count = S.view ? S.view.counts[seat] : 27;
  const cards = guessedHand(seat, count);
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "g-head";
  head.innerHTML = `<span>${tr("guessOf", T().seatsOf[seat])}</span><span class="lead-chip" id="lead-${seat}"></span>`;
  box.appendChild(head);
  if (!count) { box.insertAdjacentHTML("beforeend", `<div class="g-empty">${tr("allOut")}</div>`); return; }
  if (!cards) { box.insertAdjacentHTML("beforeend", `<div class="g-empty">${tr("updatesOnTurn")}</div>`); return; }
  box.appendChild(guessColumns(cards));
  const sure = cards.reduce((a, c) => a + Math.min(1, c.conf), 0);
  box.insertAdjacentHTML("beforeend", `<div class="g-foot">${tr("expectHits", Math.round(sure), cards.length)}</div>`);
}

function guessColumns(cards) {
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
    const list = cols.get(k).sort((a, b) => (b.hit === true) - (a.hit === true) || b.conf - a.conf);
    depth = Math.max(depth, list.length);
    list.forEach((c, i) => {
      const el = guessCard(c.id, c.conf);
      if (c.hit !== undefined) el.classList.add(c.hit ? "hit" : "miss");
      else el.style.setProperty("--confidence", `${c.conf * 100}%`);
      el.style.top = `calc(var(--g-step) * ${i})`;
      col.appendChild(el);
    });
    col.style.height = `calc(var(--g-h) + var(--g-step) * ${list.length - 1})`;
    wrap.appendChild(col);
  });
  wrap.style.height = `calc(var(--g-h) + var(--g-step) * ${depth - 1})`;
  return wrap;
}

// The play the lead estimates refer to: the selected cards when they form a
// legal play, otherwise the model's own first choice.
function subjectPlay() {
  const plays = S.insight && S.insight.plays;
  if (!plays || !plays.length) return null;
  const ids = selectedIds().sort((a, b) => a - b);
  if (ids.length) {
    const key = ids.join(",");
    const matches = plays.filter((p) => !p.pass && [...p.cards].sort((a, b) => a - b).join(",") === key);
    const match = matches.find((p) => p.type === S.preferredType) || matches[0];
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
    box.innerHTML = `<div class="mi-title"><b>${tr("aiIdleTitle")}</b></div><div class="mi-dim">${tr("aiIdle")}</div>`;
    return;
  }
  const sub = subjectPlay();
  box.innerHTML = "";
  if (!sub || !sub.play) {
    box.innerHTML = `<div class="mi-title">${tr("yourCards")}</div><div class="mi-dim">${sub ? tr("notLegal") : ""}</div>`;
    return;
  }
  const p = sub.play;
  const seats = T().seats;
  const title = document.createElement("div");
  title.className = "mi-title";
  title.innerHTML = `${sub.mine ? tr("yourPick") : tr("borelPick")} <b>${trType(p.type)}</b> <span class="mi-prob">${tr("borelProb", pct(p.prob))}</span>`;
  box.appendChild(title);
  if (p.cards.length) box.appendChild(miniRow(p.cards));
  if (p.lead) {
    const best = [0, 1, 2, 3].reduce((a, b) => (p.lead[b] > p.lead[a] ? b : a), 0);
    const line = document.createElement("div");
    line.className = "mi-lead";
    line.innerHTML = tr("nextTrick", seats[best], pct(p.lead[best])) + (p.lead[4] >= 0.01 ? tr("roundEnds", pct(p.lead[4])) : "");
    box.appendChild(line);
    for (const s of [1, 2, 3]) {
      const chip = $("lead-" + s);
      if (chip) { chip.textContent = tr("leadsNext", pct(p.lead[s])); chip.classList.toggle("top", s === best); }
    }
    $("me-lead").textContent = tr("youLeadNext", pct(p.lead[0]));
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
    const label = ins.win_settled ? (ins.win ? tr("usFirst") : tr("themFirst")) : tr("winRate", pct(ins.win));
    parts.push(`<span>${label}</span><span class="win-bar"><span style="width:${(ins.win * 100).toFixed(0)}%"></span></span>`);
  }
  if (ins.levels !== undefined && !ins.win_settled) {
    const v = ins.levels;
    const r1 = Math.round(v * 10) / 10;
    parts.push(`<span class="win-lv">${tr("expect", `${r1 > 0 ? "+" : r1 < 0 ? "−" : ""}${Math.abs(r1).toFixed(1)}`)}</span>`);
  }
  pill.innerHTML = parts.join("");
}

function renderAIList() {
  const body = $("ai-body");
  if (!S.showInsight) { body.innerHTML = ""; return; }
  const live = myPlayTurn() && S.insight && S.insightKey === S.eventCount;
  if (!live) {
    body.innerHTML = `<div class="ai-empty">${tr("aiListIdle")}</div>`;
    return;
  }
  const list = S.insight.plays;
  body.innerHTML = "";
  const top = list.filter((h, i) => i < 3 || h.prob >= 0.01).slice(0, 6);
  top.forEach((h) => {
    const row = document.createElement("div");
    row.className = "ai-row" + (h.pass ? " pass" : "");
    const p = h.prob < 0.001 ? "<0.1" : (h.prob * 100).toFixed(h.prob >= 0.1 ? 0 : 1);
    row.innerHTML = `<div class="ai-bar" style="width:${Math.max(1, h.prob * 100)}%"></div>
      <span class="ai-pct">${p}%</span><span class="ai-type">${trType(h.type)}</span>`;
    if (h.cards.length) row.appendChild(miniRow(h.cards));
    row.onclick = () => {
      if (h.pass) { S.selected.clear(); renderHand(); toast(tr("borelPasses")); }
      else selectIds(h.cards, h.type);
    };
    body.appendChild(row);
  });
  if (list.length > top.length) {
    const rest = list.slice(top.length).reduce((a, h) => a + h.prob, 0);
    body.insertAdjacentHTML("beforeend",
      `<div class="ai-empty">${tr("rest", list.length - top.length, rest < 0.001 ? "<0.1" : (rest * 100).toFixed(1))}</div>`);
  }
}

function renderInsight() {
  document.body.classList.toggle("insight-on", S.showInsight && !compactReads.matches);
  $("btn-ai").classList.toggle("on", S.showInsight);
  for (const s of [1, 2, 3]) renderGuess(s);
  renderWin();
  renderAIList();
  renderSubject();
}

function selectIds(ids, type) {
  S.preferredType = type;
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
  if (!list.length) { toast(tr("noSF")); return; }
  S.sfIdx = (S.sfIdx + 1) % list.length;
  S.selected = new Set(list[S.sfIdx].cards.map((c) => c.uid));
  renderHand();
  toast(tr("sfToast", S.sfIdx + 1, list.length, list[S.sfIdx].missing > 0), 2000);
}

function doGroup() {
  if (!S.selected.size) { toast(tr("groupFirst")); return; }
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
// A modal is rendered by a function so a language switch can redraw it.
function modal(render) {
  $("toast").classList.remove("show");
  S.modalRender = () => {
    const { body, buttons } = render();
    $("modal-body").innerHTML = "";
    if (typeof body === "string") $("modal-body").innerHTML = body;
    else $("modal-body").appendChild(body);
    const actions = $("modal-actions");
    actions.innerHTML = "";
    for (const b of buttons || []) {
      const el = document.createElement("button");
      el.className = "act " + (b.cls || "primary");
      el.textContent = b.text;
      el.onclick = () => { closeModal(); b.onclick && b.onclick(); };
      actions.appendChild(el);
    }
  };
  S.modalRender();
  $("app").inert = true;
  $("log-panel").classList.add("hidden");
  $("modal").classList.remove("hidden");
}
function closeModal() {
  $("modal").classList.add("hidden");
  $("app").inert = false;
  S.modalRender = null;
}
function dismissModal() {
  if (!S.gameId || !S.view) return;
  closeModal();
  if (S.view.result) {
    S.reviewing = true;
    renderControls();
  }
}

function chooseReading(options) {
  modal(() => {
    const box = document.createElement("div");
    box.innerHTML = `<h2>${tr("readingTitle")}</h2><p>${tr("readingBody")}</p>`;
    const list = document.createElement("div");
    list.className = "choice-list";
    for (const o of options) {
      const b = document.createElement("button");
      b.textContent = (o.label === S.preferredType ? "✓ " : "") + trType(o.label);
      b.onclick = () => { closeModal(); doPlay(o.index); };
      list.appendChild(b);
    }
    box.appendChild(list);
    return { body: box, buttons: [{ text: tr("cancel"), cls: "quiet" }] };
  });
}

function showResult(v) {
  S.reviewing = false;
  if ($("btn-result")) renderControls();
  modal(() => {
    const r = v.result;
    const usWin = r.winning_team === 0;
    const box = document.createElement("div");
    const won = v.match_over ? v.winner === 0 : usWin;
    const title = v.match_over ? (v.winner === 0 ? tr("matchWon") : tr("matchLost"))
      : (usWin ? tr("roundWon", r.gain) : tr("roundLost", r.gain));
    box.innerHTML = `<h2 class="${won ? "win" : ""}">${title}</h2><p class="sub">${tr("round", r.round)}</p>`;
    const table = document.createElement("table");
    r.order.forEach((seat, i) => {
      const tr_ = document.createElement("tr");
      tr_.innerHTML = `<td>${T().out[i + 1]}</td><td>${T().seats[seat]} (${tr("teamOf", seat % 2 === 0)})</td><td></td>`;
      if (r.hands[seat].length) tr_.lastChild.appendChild(miniRow(r.hands[seat]));
      table.appendChild(tr_);
    });
    box.appendChild(table);
    const p = document.createElement("p");
    p.textContent = tr("levelsLine", r.levels[0], r.levels[1]);
    box.appendChild(p);
    if (S.review) {
      const parts = [1, 2, 3].filter((s) => S.review.seats[s])
        .map((s) => tr("reviewPart", T().seats[s], S.review.seats[s].hits, S.review.seats[s].cards.length)).join(" · ");
      const q = document.createElement("p");
      q.className = "review-line";
      q.textContent = tr("reviewLine", parts, S.review.avg);
      box.appendChild(q);
    }
    const go = v.match_over ? { text: tr("again"), onclick: S.combined || S.trial ? showWelcome : newGame } : { text: tr("nextRound"), onclick: nextRound };
    if (v.marks) return { body: box, buttons: [{ text: tr("logTitle"), cls: "outline", onclick: () => {
      S.reviewing = true;
      renderControls();
      $("log-panel").classList.remove("hidden");
      renderLog();
    } }, go] };
    // The table behind keeps the scored guesses; let the player look, then come back.
    const look = { text: tr("seeReads"), cls: "outline", onclick: () => {
      S.reviewing = true;
      if (!S.showInsight) { S.showInsight = true; renderInsight(); }
      if (compactReads.matches) openReads();
      renderControls();
    } };
    return { body: box, buttons: S.review ? [look, go] : [go] };
  });
}

async function nextRound() {
  const data = await send("/api/next", {});
  if (data) await handle(data);
}

function showWelcome(options = {}) {
  if (S.combined || S.trial) {
    let blind = options.blind ?? true, save = options.save ?? true;
    return modal(function renderWelcome() {
      const body = document.createElement("div");
      body.innerHTML = `<button class="chip lang trial-lang">${LANG === "zh" ? "EN" : "中"}</button>
        <h2>${tr(S.gameId ? "newTitle" : "trialTitle")}</h2>
        ${S.gameId && !S.view.match_over ? `<p>${tr("newBody")}</p>` : ""}
        ${blind ? `<p>${tr("trialBody")}</p>
        <label class="consent"><input type="checkbox"> ${tr("trialSave")}</label>
        <p class="consent-note">${tr("trialNote")}</p>` : `<p>${tr("practiceBody")}</p>`}`;
      body.querySelector("button").onclick = () => setLang(LANG === "zh" ? "en" : "zh");
      if (blind) {
        const input = body.querySelector("input");
        input.checked = save;
        input.onchange = () => { save = input.checked; };
      }
      const start = S.combined ? (blind ? "startTrial" : "startPractice") : "start";
      const buttons = [{ text: tr(start), onclick: () => newGame(save, blind) }];
      if (S.gameId) buttons.unshift({ text: tr("cancel"), cls: "quiet", onclick: () => {
        if (S.view.result) showResult(S.view);
      } });
      if (S.combined) buttons.unshift({
        text: tr(blind ? "practiceMode" : "blindMode"), cls: "mode-link",
        onclick: () => {
          blind = !blind;
          modal(renderWelcome);
          $("modal-actions").querySelector(".mode-link").focus({ preventScroll: true });
        },
      });
      return { body, buttons };
    });
  }
  modal(() => {
    const m = S.modelName ? `${S.modelBrand} (${S.modelName})` : S.modelBrand;
    return {
      body: `<h2>${tr("welcomeTitle", S.modelBrand)}</h2>${tr("welcome", m)}`,
      buttons: [{ text: tr("start"), onclick: newGame }],
    };
  });
}

function showHelp() {
  modal(() => ({ body: `<h2>${tr("helpTitle")}</h2>${tr("help")}`, buttons: [{ text: tr("gotIt") }] }));
}

async function newGame(save = false, blind = S.trial) {
  if (S.busy) return;
  closeModal();
  try {
    S.busy = true;
    renderControls();
    const body = S.combined ? { mode: blind ? "trial" : "practice" } : {};
    if ((S.trial || S.limited) && S.gameId) Object.assign(body, { replace: S.gameId, since: S.eventCount });
    if (blind) {
      body.incremental = true;
      body.save = save;
      if (save) {
        body.player = storeGet("gz-player") || Array.from(crypto.getRandomValues(new Uint8Array(16)),
          (v) => v.toString(16).padStart(2, "0")).join("");
        storeSet("gz-player", body.player);
      }
    }
    const data = await api("/api/new", body);
    S.busy = false;
    S.gameId = data.id;
    storeSet("gz-game", data.id);
    S.eventCount = 0;
    S.round = 0;
    S.log = [];
    $("log-panel").classList.add("hidden");
    await handle(data);
  } catch (e) {
    S.busy = false;
    renderControls();
    if (!S.gameId) showWelcome({ blind, save });
    toast(e.message, 3000);
  }
}

// ---------- input ----------
// Move the live panels rather than duplicating the predictions or their handlers.
let compactReads;
function setupReads() {
  compactReads = window.matchMedia("(max-width: 1060px), (max-height: 560px)");
  const dialog = $("reads");
  const panels = ["win-pill", "guess-2", "guess-3", "guess-1", "me-insight", "ai-panel"].map($);
  const homes = panels.map(panel => {
    const slot = document.createComment(panel.id);
    panel.before(slot);
    return slot;
  });
  const layout = () => {
    if (compactReads.matches) $("reads-body").append(...panels);
    else {
      dialog.close();
      panels.forEach((panel, i) => homes[i].after(panel));
    }
    renderInsight();
  };
  compactReads.addEventListener("change", layout);
  layout();
  $("reads-close").onclick = () => dialog.close();
  dialog.onclick = e => {
    if (e.target === dialog || e.target.closest(".ai-row")) dialog.close();
    const card = e.target.closest(".gcard");
    if (card) {
      const guess = card.closest(".guess");
      const footer = guess.querySelector(".g-foot");
      footer.dataset.summary ??= footer.textContent;
      const previous = guess.querySelector(".picked");
      previous?.classList.remove("picked");
      if (previous !== card) card.classList.add("picked");
      footer.textContent = previous === card ? footer.dataset.summary : card.getAttribute("aria-label");
    }
  };
}

function openReads() {
  $("reads").showModal();
  $("reads-body").scrollTop = 0;
}

function setupHandInput() {
  const hand = $("hand");
  let pointer = null, mode = true, touched = new Set();
  const cardAt = (x, y) => {
    const el = document.elementFromPoint(x, y);
    return el && el.closest ? el.closest(".card[data-uid]") : null;
  };
  const apply = (el) => {
    if (!el || el.classList.contains("ineligible")) return;
    const uid = Number(el.dataset.uid);
    if (touched.has(uid)) return;
    touched.add(uid);
    S.preferredType = null;
    if (mode) S.selected.add(uid); else S.selected.delete(uid);
    el.classList.toggle("sel", mode);
  };
  hand.addEventListener("pointerdown", (e) => {
    const el = cardAt(e.clientX, e.clientY);
    if (!el) return;
    e.preventDefault();
    if (pointer !== null) return;
    pointer = e.pointerId;
    if (e.pointerType !== "mouse") hand.setPointerCapture(pointer);
    touched = new Set();
    mode = !S.selected.has(Number(el.dataset.uid));
    apply(el);
  });
  window.addEventListener("pointermove", (e) => {
    if (e.pointerId !== pointer) return;
    apply(cardAt(e.clientX, e.clientY));
  });
  const finish = e => {
    if (e.pointerId !== pointer) return;
    pointer = null;
    if (S.showInsight) renderSubject();
  };
  window.addEventListener("pointerup", finish);
  window.addEventListener("pointercancel", finish);
  hand.addEventListener("lostpointercapture", finish);
  hand.addEventListener("dblclick", (e) => {
    if (e.sourceCapabilities?.firesTouchEvents) return;
    const el = e.target.closest(".card[data-uid]");
    if (!el || S.view?.pending?.choices) return;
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
  $("btn-result").onclick = () => showResult(S.view);
  $("btn-group").onclick = doGroup;
  $("btn-reset").onclick = doReset;
  $("btn-sf").onclick = doSF;
  $("btn-clear").onclick = () => { S.selected.clear(); renderHand(); };
  $("btn-help").onclick = showHelp;
  $("btn-lang").onclick = () => setLang(LANG === "zh" ? "en" : "zh");
  $("btn-new").onclick = () => S.combined || S.trial ? showWelcome() : modal(() => ({
    body: `<h2>${tr("newTitle")}</h2><p>${tr("newBody")}</p>`,
    buttons: [{ text: tr("cancel"), cls: "quiet" }, { text: tr("newMatch"), onclick: newGame }],
  }));
  const toggleInsight = () => {
    if (S.trial) return;
    if (compactReads.matches) {
      S.showInsight = true;
      openReads();
      refreshInsight();
      return;
    }
    S.showInsight = !S.showInsight;
    storeSet("gz-insight", S.showInsight ? "1" : "0");
    refreshInsight();
  };
  $("btn-ai").onclick = toggleInsight;
  $("btn-counter").onclick = () => {
    S.showCounter = !S.showCounter;
    storeSet("gz-counter", S.showCounter ? "1" : "0");
    renderCounter();
  };
  $("btn-log").onclick = () => { $("log-panel").classList.toggle("hidden"); renderLog(); };
  $("log-body").onclick = (e) => markPlay(e.target.closest("button[data-event]"));
  document.addEventListener("pointerdown", (e) => {
    if (!e.target.closest("#log-panel, #btn-log")) $("log-panel").classList.add("hidden");
  });
  document.querySelectorAll("[data-close]").forEach((b) => {
    b.onclick = () => $(b.dataset.close).classList.add("hidden");
  });
  $("modal").onclick = (e) => {
    if (e.target === $("modal")) dismissModal();
  };
  window.addEventListener("keydown", (e) => {
    if ($("reads").open) return;
    if (S.modalRender) {
      if (e.key === "Escape") dismissModal();
      return;
    }
    if (e.key === "Escape") $("log-panel").classList.add("hidden");
    if (e.target.closest?.("#log-panel")) return;
    if (e.key === "Enter") $("btn-play").classList.contains("hidden") ? $("btn-tribute").click() : $("btn-play").click();
    else if (e.key === " ") { e.preventDefault(); $("btn-pass").click(); }
    else if (e.key === "h" || e.key === "H") $("btn-hint").click();
    else if (e.key === "v" || e.key === "V") toggleInsight();
  });
  window.addEventListener("resize", () => S.view && renderHand());
  setupReads();
  setupHandInput();
}

async function boot() {
  applyStatic();
  renderLadder();
  setup();
  renderCounter();
  renderInsight();
  try {
    const infoRes = await fetch("/api/info");
    if (!infoRes.ok) throw new Error();
    const info = await infoRes.json();
    S.combined = !!info.combined;
    S.limited = !!info.limited;
    applyBrand(S.combined ? { ...info, trial: true } : info);
  } catch (e) {
    modal(() => ({ body: tr("noServer"), buttons: [{ text: tr("retry"), onclick: () => location.reload() }] }));
    return;
  }
  const saved = storeGet("gz-game");
  if (saved) {
    try {
      S.gameId = saved;
      const data = await api("/api/state", { id: saved });
      if (data.more) {
        // Restore the existing log without replaying all earlier animations.
        data.events.slice(-600).forEach((ev, i, tail) =>
          recordEvent(ev, data.event_count - tail.length + i));
        applyBrand(data);
        S.eventCount = data.event_count;
        renderSnapshot(data);
        await handle({ ...data, events: [] });
        return;
      }
      const tail = data.events.slice(-600);
      tail.forEach((ev, i) => recordEvent(ev, data.event_count - tail.length + i));
      applyBrand(data);
      S.eventCount = data.event_count;
      renderSnapshot(data);
      refreshInsight();
      if (data.result && (data.phase === PHASE_ROUND_END || data.match_over)) showResult(data);
      toast(tr("restored"), 1500);
      return;
    } catch (e) {
      S.gameId = null;
      toast(e.message, 2600);
    }
  }
  showWelcome();
}

boot();
