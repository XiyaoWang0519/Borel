# Play against Borel in a browser

`play/server.py` serves a single-page Guandan table (`play/web/`) against
the **Borel** model family. One person sits at the bottom seat. By default the
partner and both opponents are the same history Transformer checkpoint (the
table automatically labels `Borel 1 Sketch`, `Borel 1 Lemma` or `Borel 1
Theorem` from the loaded checkpoint). A game is a full match from level 2
through A, under the `house` rules. Model seats play greedily from their own
observation plus the shared public stream, and use the engine tribute
heuristic, as in evaluation, unless the checkpoint was trained with learned
tribute (`--tribute-policy` overrides it). The model then also chooses the
exchanges and 提示 works for the player's own tribute and return.

The default checkpoint, in both `play/server.py` and `play/share.sh`, is
`.work/velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt`: **Borel 1
Sketch**, the final checkpoint of the November 30 run, +0.200 levels per deal
against DanLM ([evaluation](../docs/reports/greedy-fresh-u33728-2026-12-05.md)).
It is local evidence, not tracked in git. `CHECKPOINT` swaps it, for example
for `u33728.slim.pt` from the
[`models` release](https://github.com/XiyaoWang0519/Borel/releases/tag/models)
([list](../README.md#checkpoints)) or a `Borel 1 Lemma` / `Borel 1 Theorem`
checkpoint.

```sh
play/share.sh            # local + LAN link
play/share.sh --public   # also a temporary https://*.trycloudflare.com link
CHECKPOINT=.work/models/u33728.slim.pt play/share.sh
```

`CHECKPOINT` also accepts an [exported Borel actor](../eval/README.md#inference-and-result-files).
`PORT` changes the port (default 18688). Games live in server memory. Refresh
rebuilds the log from public events. A restart loses all games. Creating a
game removes tables idle for six hours and, at capacity (64), the least
recently used idle table. Requests in progress protect their own table.

Every `/api/play` and `/api/next` request must send the game `id` and the
last observed `event_count` as `since`. On HTTP 409 adopt the returned view
and let the player decide again. A pass is an explicit empty `cards` list.
Apply hints and insights only to the matching game and event count.
One lock serializes actions on a match, another protects shared model
inference. Reading an unrelated table needs neither the first match's
lock nor the model. The server keeps the deal seed and other seats'
forced-pass flags private. Anti-tribute publicly reveals the red jokers.

The ordinary table listens on all interfaces (`--host 0.0.0.0`) without a login, so
anyone who can reach the port can open a game. `play/share.sh` does not pass a
host; run `python -m play.server --host 127.0.0.1` to keep it local. `--public`
needs `cloudflared` installed and puts the table on the internet.

## Hosted trial

See the [private deployment guide](deploy/README.md) for the separate
`play.public` entry point, CPU build, final weights, Caddy, systemd, rate
limits, capacity and shutdown. Keep the development server and its
`--public` sharing helper out of this deployment.

The hosted blind table uses [dedicated CPU processes](inference.py).
Each loads the same two frozen policies and checks their identities at startup.
The web process owns all matches. A worker receives the public stream and
only the acting seat's observation and candidates, runs one FP32 greedy
decision and returns its index. The ordinary table uses the same shared
CPU budget and keeps its existing in-process policy.

The browser requests `incremental: true` when starting a blind game. While
`more` is true, it posts `id` and `since` to `/api/continue` during the current
animation. Each response contains at most one AI play, including passes.
Refresh can resume a partial turn via `/api/state`. Clients omitting the flag
receive the whole turn as before.

## Practice and blind matches on one local table

Add `--practice` to a blind lineup to offer both modes on the same page.
The practice checkpoint controls all three AI seats in ordinary games.
The partner and two opponent arguments define the blind lineup below.

```sh
export PYTHONPATH=python:oracle:.
.work/external/danlm-venv/bin/python -m play.server --port 18689 \
    --practice "$PRACTICE" --checkpoint "$PARTNER" --trial "$A" "$B" \
    --records .work/play-trial/my-lineup --tables 4
```

Open `http://localhost:18689/` to start a blind trial. The **Practice** link
in the dialog switches to ordinary play. **New match** always defaults to a
blind trial, even after practice. Refresh resumes the current match in its
original mode. Practice enables hints and Borel view and never saves an
evaluation replay. The blind match dialog defaults to saving. Switching
back to practice releases the blind seat. The server keeps separate match
registries, shares one inference slot by default (use `--workers` for more),
and applies the local-only HTTP
and font restrictions to both. The table limit applies to blind matches.

## Blind evaluation on localhost

Use two distinct opponent policies. The fixed partner may use the same
checkpoint as either opponent. Each seat acts on its own observation. A fair
draw assigns **both** opposing seats to one of the two rivals for a whole match.
The table omits model names, hints, predictions and remote fonts. All three
models use the tribute heuristic.

```sh
export PYTHONPATH=python:oracle:.
PY=.work/external/danlm-venv/bin/python
"$PY" -m play.server --checkpoint "$PARTNER" --trial "$A" "$B" --records .work/play-trial
```

Open `http://127.0.0.1:18688`. Eight matches can stay open by default
(`--tables`). Four seats at different tables can compute concurrently, with
one CPU thread per decision. An idle match expires after 30 minutes. Full
tables return HTTP 429. Restarting loses live games. This prototype accepts
loopback requests only. Keep it off public tunnels and training machines.

The browser preselects saving for each new blind match. Unchecking it before
starting skips recording, even after switching languages or modes in the dialog.
The server still requires an explicit `save: true` from the client. It saves a hashed
random browser ID, assignment, seed and moves to a private file at match
start, each round end and every mark. In the play log, tap **?** next to an
AI move to flag or unflag it. Records are for evaluation only. Use a separate
directory for each model lineup and engine version.

```sh
"$PY" -m play.trial .work/play-trial             # counts and human win rates
"$PY" -m play.trial .work/play-trial --marks     # each marked play, acting seat's view
"$PY" -m play.trial "$FILE"                     # replay and verify one saved prefix
```

The summary shows starts, completed first rounds and full matches separately.
Replay inspection uses the engine without loading PyTorch. `--marks` walks
each match once up to the last requested decision and preserves the order of
the saved marks. Pass just the file path to verify the whole saved prefix.
Each browser counts equally within an arm. The paired difference subtracts
the human win rate against B from that against A for browsers finishing both.
A positive difference favors B. A browser is a proxy for a person. Voluntary
participation and unfinished matches can bias the comparison. See the
[local load test](../docs/reports/table-trial-2026-12-14.md).

## Controls and display

Controls: tap or swipe across cards to select; 理牌 puts the selection into
its own column, 还原 restores the automatic order, 同花顺 cycles through
straight flushes in hand, 提示 cycles legal plays in the model's own
preference order for the player's seat. Keyboard: Enter plays, Space passes,
H hints, V toggles the AI view. `?fast` in the URL shortens animations for
testing.

On phones the hand uses the available height for deeper, stationary touch
targets. Tap or swipe to select and repeat to deselect. On a short portrait
table the four plays occupy separate quadrants. In practice, **Borel view**
opens a scrollable sheet on narrow or short displays. Tap a projected card
for its confidence, tap again for the summary, or choose a suggested play
to return to the table with that selection. Blind matches omit the sheet.

Language: the table runs in Chinese or English. The `中 / EN` button in the
top bar switches it (remembered in the browser); the first visit follows the
browser language, and `?lang=zh` or `?lang=en` in the URL forces one. The
server stays Chinese-only: `app.js` translates its play-type labels and error
messages for the English page.

Look: the owner's personal design system (white, black and sky blue, with
tree green as the one companion), in Day by default and Night when the system
is set to dark. Colours have fixed jobs: blue for our team, green for
everything the Borel view estimates, black for the main action, white for
cards. Newsreader sets the numbers you read at a glance, Instrument Sans the
interface and IBM Plex Mono the small labels; they load from Google Fonts and
fall back to system fonts offline. Radius 3px, pills only for buttons, no
shadows. While a seat thinks, a short string closes into a ring and opens
again; plays slide in from their seat and the deal fans in, and both become a
fade when the system asks for reduced motion. The level ladder in the top bar
is a two-row score card (us, them) over the ranks 2 to A.

记牌器 (on by default, its own switch) shows, per rank, how many cards the
other three seats still hold: two decks minus the player's hand minus every
card played this round. The level rank sits after the jokers and its tooltip
gives the remaining wild hearts. The model seats see the same information in
their observation.

Borel 视角 (off by default, so a guest sees an ordinary table) shows what the
model would believe sitting in the player's seat, read from the checkpoint's
own prediction heads at each of the player's play decisions (`/api/insight`):

- beside each other seat, a projected hand: the closest integer deal to the
  model's expected card ownership that matches the public hand sizes.
  `play.predictions.projected_hands` reserves known tribute, return and
  anti-tribute cards before assigning the remaining copies. Green fills each visible card from
  the bottom in proportion to confidence. Hover over a card to see its confidence
  as a percentage, including the original estimate during round review. The line below gives the expected number right
  (the sum of the card confidences). Between the player's turns the cards a
  seat plays are removed from its projection. When the round ends and the
  hands are shown, the browser scores every projection of the round against
  the real hands (a seat's hand at that moment is its final hand plus what it
  played since): the panels mark hits and strike misses in the last
  projection, with each seat's average over the round, and the result dialog
  lists them. Nothing is scored before the hands are public;
- in the top bar, the team's round win probability and the expected levels
  gained. The percentage uses a logistic calibration fitted for that
  checkpoint (`play/calibration/`, made with `play.ttigd_calibrate`); for
  u36000 the held-out Brier score on 192 self-play deals is 0.181 (a
  constant 50% scores 0.250). Without a calibration only the level estimate
  shows. Once a seat is out the winning team is settled and shown as such;
- the probability that each seat leads the next trick after a play (the lead
  head): for the selected cards when they form a legal play, otherwise for
  the model's first choice. Each seat's box carries its own number;
- the model's probability for each legal play from the player's seat, top
  entries listed (tap a row to select those cards).

The human and the model choose from the same full list of legal plays: different
natural suits and lower or higher declarations of the same cards are separate
choices. When the selected cards have several readings the player picks one; the
picker and the AI panel name the triple of a full house, the window of a
sequence and the declared rank of a wild single or pair. Forced passes are
automatic. Ordinary opponent badges show counts at ten cards or fewer.

## WeChat mini-game: visible round input

`python -m play.wechat --checkpoint PATH` reads one JSON object per line and
prints a greedy decision (physical cards, type and declaration key) or an
error. Run with the project interpreter and `PYTHONPATH=python:.`. The
checkpoint stays in memory between requests. This entry point takes an
already transcribed independent round, before any tribute exchange, using
the house rules. Window recognition and input are separate from this command.

A snapshot contains `initial_hand` (27 faces), `hand` (currently visible
faces), `leader` (first seat), `level` (e.g. `"2"` or `"10"`), `team_levels`
(two such ranks, own team first), and `events` from the first play. Seat 0
is us and seats increase in play order. Face names use engine notation
(e.g. `"ST"`, `"H2"`, black joker `"SB"`, red joker `"HR"`).
Each event has `seat` and `cards` (empty for pass). Ambiguous readings need
the engine's `type` and numeric `key`. The command checks the turn, hand
and deck inventory before scoring candidates. It requires every public play
and pass and does not reconstruct history from the latest frame alone.

## Native TTIGD window on macOS

The experimental one-round controller uses the vertical classic card skin and
a visible opening deal. It reads both teams' ranks and the active team's
indicator when the table shows two badges. A single-badge table uses its
displayed rank for both teams. At our turn the controller reads
the visible plays in seat order from one table image. It classifies rank and suit glyphs with OpenCV, replays the public
transcript through `play.wechat.choose`, and clicks the checkpoint's physical
cards or its pass button. Window capture and input require Screen Recording
and Accessibility permission for the launching process. It targets the window
titled 天天爱掼蛋 owned by ttigd-reborn-mobile and checks focus before clicking.

In the project Python environment install `opencv-python-headless` and
`pyobjc-framework-Quartz` (macOS). Run from the project root, with a fresh
output directory for each round:

```sh
PYTHONPATH=python:. .work/external/danlm-venv/bin/python -m play.ttigd_live \
  --checkpoint .work/velocity-greedy-fresh-2026-11-30/eval/update-018476.pt \
  --run-dir .work/ttigd-live/run-001
```

Add `--overlay` to show up to four legal plays, their policy softmax probabilities,
and a check beside the chosen play. A transparent panel follows the game window and anchors predictions beside the four avatars. The bottom strip marks the selected play in amber with a checked 已选 label and displays its physical cards next to our own avatar. The panel passes
clicks through, and keeps the latest decision visible between turns. Probabilities
use the complete legal set as the denominator. The live player picks greedily.
Rankings are also saved in the decision rows of `events.jsonl`.

For u18476 the overlay also shows estimated team win probability and expected
net levels before the play. The outcome head regresses the round return. Its
win percentage uses a checkpoint-specific logistic calibration on 384 independent
four-seat greedy self-play deals. On 192 separate deals (3,263 observer decisions
before the first finisher) the equally deal-weighted Brier score was 0.190
(constant 50% gives 0.250). In the 20–40% bin the mean estimate was 30%
and the observed win frequency was 43%. Ranked opponents may play differently.
After the first finisher the panel reports the team that secured first place.
Other checkpoints require a matching actor digest for a calibrated percentage.

Each opponent's tag gives its most likely first response and the joint probability
of that seat and action. For a seat with under 1% total response probability it shows
the seat total instead. Each avatar has its own next-trick lead estimate; the bottom
strip shows round end when that outcome exceeds 50%. The holdings
tag for each other seat shows a complete estimated hand in bottom-aligned rank columns, with jokers and the level rank first, as in the game. All three
hands are allocated together from the unseen copies, matching public hand sizes
and minimizing squared deviation from the model’s expected face counts. The JSONL `predictions` field contains
the full distributions. These display fields are computed from the same actor
observation as the policy. Reproduce the calibration with
`python -m play.ttigd_calibrate --checkpoint PATH --raw observations.csv --output mapping.json`.

On the supported table skin the adapter recognizes the multiplier prompt
and presses 不加倍. When it identifies an own-seat tribute or return prompt,
it passes the visible hand and selectable faces to the engine's
`tribute_bot`. A return that depends on the recipient requires a readable
partner placement badge. The independent-deal reconstruction uses the
post-exchange hand and omits public tribute history.
For an ambiguous TTIGD full house the adapter uses the visible three-card
group followed by the pair to resolve the wildcard. For other ambiguous
opponent plays it tries the reading best supported by the displayed order.
It logs alternative readings and checkpoint choices within the turn's time
budget. A confirmed disabled submit button for the exact selection, a
pass-only prompt, or a later public action can eliminate a reading. The
controller captures fresh frames when the visible controls and model choice
disagree, updates the public plays, and asks the same checkpoint again.
Illustrated table jokers can also be identified by the red or dark ink of
their vertical corner letters. Hand recognition checks the full height of
an eight-card stack. The table reader cross-checks visible opponent counts
and finish badges before accepting a play, and re-reads partial plays
during card animations. After a submit, the controller verifies the
physical hand change before recording the action as confirmed.
The overlay labels probabilities from the preferred history. After a pass
the engine's next seat allows an
immediate lead from a finished partner without waiting for an opponent clock.

For a persistent window capture stream, build the optional ScreenCaptureKit
helper before starting. Without it the controller uses macOS `screencapture`.

```sh
mkdir -p .work/ttigd-live/build
xcrun swiftc -O -parse-as-library play/ttigd_capture.swift -o .work/ttigd-live/build/ttigd-capture
xcrun swiftc -O play/ttigd_text.swift -o .work/ttigd-live/build/ttigd-text
```

Start before matchmaking and wait for the `armed` record from ten consecutive
window captures. Keep the game in front. The JSONL distinguishes policy
outputs from submissions and subsequent observed actions. The run directory
also holds pre-action frames and the most recent window captures. A visible
trustee, unresolved declaration, incompatible skin, or input mismatch can
prevent a complete model-controlled round. The December 3 trial entered app
trustee after the original window-capture API stalled; continuous capture
using the replacement backend was tested on the remaining live table.

For a series, start on 竞技排位 and use `-m play.ttigd_ranked` with the
same checkpoint and overlay flags, a fresh series directory, and
`--games 10`. Each game has its own log, entry and settlement frames.
The series controller returns to the ranked lobby between games and only
counts a settlement after it has observed a deal. It leaves the final
settlement on screen. Between games it dismisses recognized store offers,
confirms level rewards, and accepts the explicit free 30,000-egg video relief
prompt. It resumes from the game window as soon as the prompt clears.
A partly trustee-controlled game counts as an
attempt and must be identified separately when reviewing results.
Use `--until-clean 10` in place of `--games` to continue until ten
consecutive verified games. Each game records its submitted and observed
own moves, a positive end-of-hand or ranked settlement, any errors, and
its resulting streak in `outcome.json` and `events.jsonl`.
A match resumed by the series controller starts a new streak on the next deal.
The [December 3 ranked trial](../docs/reports/ttigd-ranked-u18476-2026-12-03.md)
records ten consecutive settlements and the action-by-action verification.
