# Play against the model in a browser

`play/server.py` serves a single-page Guandan table (`play/web/`). One person
sits at the bottom seat; the partner and both opponents are the same history
Transformer checkpoint. A game is a full match from level 2 through A, under the
`house` rules. Model seats play greedily from their own observation plus the
shared public stream, and use the engine tribute heuristic, as in evaluation.

The default checkpoint, in both `play/server.py` and `play/share.sh`, is
`.work/velocity-milestones/m7-u73780.pt`: an October 2026 milestone of the paused
main line. It is local evidence, not tracked in git, and neither the latest nor
the strongest checkpoint; see [STATUS.md](../docs/STATUS.md). It predates the
November 29 change to the legal plays, so it now sees candidates it was never
trained on (a wild card declared at a lower rank), and its play here is not
comparable with earlier results
([review, last section](../docs/reports/play-support-review-2026-11-29.md)).

```sh
play/share.sh            # local + LAN link
play/share.sh --public   # also a temporary https://*.trycloudflare.com link
```

`CHECKPOINT=... play/share.sh` swaps the model; `PORT` changes the port
(default 18688). Games live in server memory: a refresh resumes the same
match, a server restart loses it.

The server listens on all interfaces (`--host 0.0.0.0`) without a login, so
anyone who can reach the port can open a game. `play/share.sh` does not pass a
host; run `python -m play.server --host 127.0.0.1` to keep it local. `--public`
needs `cloudflared` installed and puts the table on the internet.

Controls: tap or swipe across cards to select; 理牌 puts the selection into
its own column, 还原 restores the automatic order, 同花顺 cycles through
straight flushes in hand, 提示 cycles legal plays in the model's own
preference order for the player's seat, and the AI 概率 panel (on by
default) lists the model's own probability for each legal play from the
player's seat (all house actions, negligible probabilities summarized); tapping a
row selects those cards. Keyboard: Enter plays,
Space passes, H hints. `?fast` in the URL shortens animations for testing.

The human and the model choose from the same full list of legal plays: different
natural suits and lower or higher declarations of the same cards are separate
choices. When the selected cards have several readings the player picks one; the
picker and the AI panel name the triple of a full house and the window of a
sequence. Forced passes are automatic.
