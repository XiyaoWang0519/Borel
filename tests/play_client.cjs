// Run the actual page logic without booting a browser or connecting to a table.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const page = fs.readFileSync("play/web/app.js", "utf8").replace(/boot\(\);\s*$/, "");
const context = vm.createContext({ assert, location: { search: "?lang=en" } });

vm.runInContext(page + `
(async () => {
  // Keep deep stacks selectable on small screens and bound sparse hands on tall phones.
  assert.equal(phoneStep(520, 5, 1, 40), 17);
  assert.equal(phoneStep(700, 4, 1, 48), 30);
  assert.ok(phoneStep(700, 6, 2, 48) < phoneStep(700, 6, 1, 48));
  assert.equal(phoneStep(830, 1, 1, 65), 30);

  S.snaps = [{ guess: { 1: [[21, 0.613], [22, 0.4]] }, after: { 1: [] } }];
  const review = scoreGuesses({ 1: [21] });
  assert.equal(review.seats[1].cards[0].conf, 0.613);
  assert.equal(review.seats[1].cards[1].conf, 0.4);
  S.snaps = [];

  const low = { cards: [21], type: "单张 5" }, high = { cards: [21], type: "单张 7" };
  S.hand = [{ id: 21, uid: 1 }];
  S.insight = { plays: [low, high] };
  renderHand = () => {};
  selectIds([21], high.type);
  assert.equal(subjectPlay().play, high);
  assert.equal(trType(high.type), "Single 7");

  S.gameId = "a";
  S.eventCount = 8;
  api = async (path, body) => {
    assert.equal(body.since, 8);
    return { id: "a", event_count: 8, hints: [low] };
  };
  assert.equal((await loadHints())[0], low);
  const late = decisionView("/api/insight");
  S.gameId = "b";
  assert.equal(await late, null);
  let updated = 0;
  resync = async () => { updated++; };
  api = async () => ({ id: "b", event_count: 12, stale: true });
  assert.equal(await decisionView("/api/hint"), null);
  assert.equal(updated, 1);

  renderLogIfOpen = () => {};
  recordEvent({ kind: "anti_tribute", holders: [1, 3] });
  recordEvent({ kind: "play", seat: 3, pass: true });
  assert.ok(S.log[0].fn().includes("Right & Left"));
  assert.equal(S.log[1].fn(), "Left: pass");
  LANG = "zh";
  assert.ok(S.log[0].fn().includes("下家和上家"));
  assert.equal(S.log[1].fn(), "上家：不出");
  S.trial = true;
  api = async () => assert.fail("trial requested a hint");
  await doHint();
  recordEvent({ kind: "play", seat: 0, pass: true }, 5);
  recordEvent({ kind: "play", seat: 2, pass: true }, 6);
  assert.equal(S.log.at(-2).event, null);
  assert.equal(S.log.at(-1).event, 6);

  const order = [];
  renderControls = refreshInsight = () => {};
  renderSnapshot = data => order.push("done " + data.event_count);
  showEvents = async data => {
    assert.ok(S.busy);
    order.push("show " + data.event_count);
  };
  api = async (path, body) => {
    assert.equal(path, "/api/continue");
    assert.equal(body.id, "b");
    order.push("get " + body.since);
    return { id: "b", event_count: body.since + 1, more: body.since < 8 };
  };
  await handle({ id: "b", event_count: 7, more: true });
  assert.deepEqual(order, ["get 7", "show 7", "get 8", "show 8", "show 9", "done 9"]);
  assert.equal(S.busy, false);
})()`, context).catch(error => { console.error(error); process.exitCode = 1; });
