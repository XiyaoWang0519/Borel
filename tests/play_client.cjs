// Run the actual page logic without booting a browser or connecting to a table.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const page = fs.readFileSync("play/web/app.js", "utf8").replace(/boot\(\);\s*$/, "");
const context = vm.createContext({ assert, location: { search: "?lang=en" } });

vm.runInContext(page + `
(async () => {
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
})()`, context).catch(error => { console.error(error); process.exitCode = 1; });
