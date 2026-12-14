[中文](longrun-segment2-2026-09-25.md) | **English**

# Long run, segment 2: continuation, EMA and candidate expansion (2026-09-25)

Following [segment 1](longrun-segment1-2026-09-25.en.md), this segment starts from the end point of segment 1's lr1e-5 arm and runs two arms at the same time on one
RTX 4090 secure (quota 31.1, 4 actors per arm, 2 engine threads per actor),
each trained for 5 hours, UTC 16:16-21:24. The tool kit is in `.work/runpod-seg2-2026-09-25/`,
and the full run directories from the pod (metrics, logs, checkpoints, league snapshots) were pulled back to
`pod-runs/GuanZero/runs/`. The source is `b3731fa` plus the uncommitted `policy_ema` change.

Shared settings for both arms: learning rate 1e-5, seed 2026092502, and an opponent pool made of segment 1's pool plus segment 1's end point.

- **Continuation (cont)**: trained the same way as segment 1, with `policy_ema = 0.9999` additionally enabled (once per optimizer step),
  and the averaged weights written to `latest-ema.pt`. The averaged weights are used only for evaluation and do not take part in training (see
  `tests/test_policy_ema.py`), so the EMA line and the continuation are the same training run.
- **Candidate expansion (union)**: the reference policy's top-32 plus 8 uniformly random candidates, which is
  the overnight union setting. This is a 5-hour test of the G7 gate.

## Results

"Against the five-hour end point" uses the same fixed 4,000 deals used since segment 1, so the curves of the two segments can be joined.
"Against DanLM" uses 1,000 fixed deals, with an interval of about ±0.06.

| | Segment 1 end point (5 hours total) | Segment 2 end point (10 hours total) |
|---|---:|---:|
| Continuation, vs five-hour end point | +0.152 | **+0.208** |
| EMA weights, vs five-hour end point | — | +0.219 |
| union, vs five-hour end point | — | +0.175 |
| Continuation, vs DanLM | −1.878 | −1.885 |
| EMA, vs DanLM | — | −1.911 |
| union, vs DanLM | — | −1.883 |

The end points were also played directly against each other on new deals, two batches of 8,000 each; the difference is the net level difference per deal:

| Comparison | seed 2026092541 | seed 2026092542 |
|---|---:|---:|
| EMA minus continuation | +0.008 [−0.019, +0.035] | +0.028 [+0.001, +0.055] |
| union minus continuation | **−0.047** [−0.077, −0.018] | **−0.055** [−0.082, −0.026] |

## Conclusions

- **Continued training still gets stronger, but there is no progress against DanLM.** Against the five-hour end point, segment 2 gained another
  +0.056, yet against DanLM it stayed at −1.88 to −1.91, the same as the segment 1 end point (both within the error of 1,000 deals).
  This fits the judgment that "self-play is starting to hit diminishing returns": the model gets stronger against itself and the league, but has not learned
  the endgame interception against DanLM's style of play (see the diagnosis in the segment 1 report). So the MLP is no longer continued on its own,
  and the next step turns to Stage C: endgame-targeted training, and the Transformer policy.
- **EMA may help a little.** Both head-to-head batches lean positive, one of them barely significant, averaging about +0.018. It does not affect training
  and has no extra cost, so future long runs can enable `policy_ema = 0.9999` by default and use the averaged weights for evaluation and as the outward-facing model.
  Whether it is really stronger still needs to be watched in later experiments.
- **Candidate expansion (union) is worse, and G7 does not pass.** Both batches are significantly negative (about −0.05). At overnight's
  75 minutes it was level (+0.002); the gap appeared once the run was extended to 5 hours. The top-32 pruning stays as the default.

## Operations log

- **Launch:** First tried a community 5090, which was stuck on "waiting for container" for 19 minutes and never started, so it was deleted.
  Then two 4090 setups failed: the source package was made with macOS `tar` and carried in hidden AppleDouble
  `._*` files, and CMake compiled `._*.cpp` as source files, which failed. Switching to
  `COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs`, and unpacking and building locally first to verify,
  fixed it. These failures cost about $0.2 extra in total.
- **Wrap-up:** After both arms finished, the monitor automatically ran `fetch_runs.py` (pack, verify sha256, unpack),
  then evaluated the end points and the head-to-head between the two arms, and deleted the pod within 10 minutes of training ending. The segment 1 problem of
  "pod left running, logs lost" did not recur.
- **Cost:** pod 5.72 hours, $4.26.
