[中文](repo-reorg-2026-11-29.md) | **English**

# Code base and documentation cleanup (2026-11-29)

This is a record of a cleanup. It contains no new playing-strength measurement and no change to the rules engine, the model architecture or the training recipe.
Goal: make the documentation and code better organized, easier to read and easier to search, and make it easier for a future AI to take over.

The work was split across several models: five read-only inspections (code structure, a newcomer's view, a document inventory, whether documents match code, tests and tooling),
which were merged into one plan; the changes were then made in separate pieces and reviewed afterwards by models that had not taken part.

## 1. Documentation

| What changed | Before | After |
|---|---|---|
| Status page `docs/STATUS.md` | 219 lines, text kept being appended at the top, and the page contradicted itself (it said no job was queued and also that 23390 was queued) | 112 lines: what is running, one strength table covering the four training lines, what is not yet understood, and what waits for the owner's decision. The old text was stored unchanged in `docs/archive/STATUS_HISTORY.md` |
| Training guide `docs/TRAINING.md` | 682 lines of notes stacked by date, without a single training or evaluation command that could be run directly | 398-line operating manual: environment, the full command line of the current job, packaging and submission, how to check, how to resume, where archives are, standard evaluation. The old paragraphs were moved unchanged to `docs/archive/TRAINING_EVIDENCE.md` |
| Report index `docs/reports/README.md` | All 202 reports were present, but the first section mixed 70 of them and 19 sat after the closing note at the bottom; plans and results could not be told apart | Split into 11 sections by question, newest first, one line per report: date, title, tag (current / historical / negative result / superseded / plan, not executed), one-sentence conclusion |
| Topic pages `docs/topics/` | None | Three "what we know today" pages: [whether earlier rounds are used](../topics/history-use.en.md), [training speed](../topics/speed.en.md), [action set and Botzone](../topics/action-set-and-botzone.en.md) |
| Historical files | Mixed with the documents in use, in `docs/` and the root directory | Ten moved to `docs/archive/` (M0-M2, Stage B, Stage C, STATUS_HISTORY, TRAINING_EVIDENCE, PERF_TODO, COMPUTE_GUIDE, WORK_LOG), each with a one-line "archived" note |
| Report data files | 52 JSON/CSV files mixed with 202 reports in one directory | Moved to `docs/reports/data/`; file contents unchanged byte for byte |
| Broken links | 120 (73 pointed to scripts deleted on November 29, 46 were absolute paths into the old project directory) | All fixed: deleted scripts now point to the file at commit `767f7f9`; absolute paths became relative paths |
| Design and specifications | `DESIGN.md` described the September model; `STATE_SPEC.md` and others disagreed with the code in several places | `DESIGN.md` gained section 7.6 describing the model trained now, with dated notes under outdated paragraphs; the three specifications were corrected against the code; `RULES.md` changed only three section numbers |
| Directory descriptions | None | `train/`, `eval/`, `tests/`, `bench/`, `scripts/` and `train/configs/` each have a README explaining what every file does. `train/README.md` contains a checklist of "what to change when adding an input to the model" |
| `AGENTS.md`, `docs/README.md` | The October 6 version; the build commands did not run on this machine, and the directory table omitted `train/` and `eval/` | Commands work, the directory table is complete, and four new rules were added (see section 4) |

Deleted files: nine files that nothing referenced (three trial JSON files, six old README figures). No wording in any old report was changed.

## 2. Tools

- `./scripts/check.sh` now runs all checks on this machine with one command. Before, it looked by default for a `.venv` that does not exist and failed at the first step.
- New `scripts/check_docs.py`: checks that every document link opens, that every report appears exactly once in the index, and that no personal home-directory path is hard-coded. It is wired into `check.sh` and CI.
- New `scripts/eval_danlm.sh`: the standard evaluation against DanLM (deal-set seed 2026111001, tribute-card ratio 0.5, 4,000 deals by default); it does not overwrite existing result files.
  If the rules engine an archive was trained with is not the same version as the engine now evaluating it, it prints a warning first (every archive from before November 29 triggers it).
  It replaces `scripts/eval_night.sh` (which read a directory that no longer exists and still used the October deal set).
- New `scripts/make_slim.py`: makes an evaluation-only small copy of an archive (drops the opponent pool, about 0.8 GB down to 0.1 GB) and verifies that the weights used for playing are unchanged.
  Before, this script existed only in `.work/`, yet the training guide depended on it.
- New `pyproject.toml` (tool settings only): running tests no longer needs a hand-written `PYTHONPATH`; a lint that checks only for "unused names" was added.
- CI gained the random-deal test that existed locally but not in CI, and the documentation check.

## 3. Code

Nothing was renamed and no file was moved. The changes fall into three kinds.

**Preventing accidents.** Four evaluation commands (`eval.danlm.arena`, `eval.danlm.batched_arena`, `eval.crossplay`, `eval.stage_b_baseline`)
used to write their results, when `--output` was omitted, into the historical result files already committed under `docs/reports/`, silently overwriting old evidence. Omitting `--output` is now an error.
`eval/ogd_adapter/probe_rules.py` is the same: it used to rewrite `docs/ogd_parity_probes.md` on every run, and now requires an explicit output location.

**Seven small defects**, each with a test that "fails before the fix and passes after":

1. Writing `sampler=belief` or `time_ms=1e2` in the search settings raised an error, so options that were supposed to be supported could not be selected.
2. The attention diagnostic tool crashed on models that take the "remaining cards" input.
3. When resuming training, `--resume-set torch_threads=N` changed the thread count only in the record and had no effect.
4. Exporting a Botzone model "succeeded" even for models the Botzone player does not support, producing a file that could not start; the export is now refused.
5. Training parameters could be set to `nan` or `inf` (not a number, infinity) without being stopped.
6. `eval/tribute_review.py` started running as soon as it was imported.
7. `eval/ogd_adapter/bridge.py` hard-coded an absolute path that no longer exists.

**Two small structural changes.** When loading a model, the archive file used to be read twice and is now read once (saves memory and disk reads, and avoids the file being swapped out by the training process between the two reads);
the function that computes the "model fingerprint" moved from the evaluation code to `infra/model_identity.py`, so the training code no longer depends on the evaluation code.

A batch of unused imports was also removed, and outdated section numbers and file paths in comments were corrected.

## 4. New rules so it does not get messy again

Written into `AGENTS.md`, which every AI reads before starting work:

- The status page is **rewritten** section by section each time, not appended at the top; outdated content moves to the archive.
- A new report adds one tagged line to the index; when a conclusion changes, the matching topic page is changed too.
- The model's "forward pass" exists in the code as several parallel implementations (reference implementation, merged snapshot, CUDA graphs, cache paths, the NumPy version used by Botzone).
  A change to model inputs must cover all of them, or make the ones that were not changed refuse explicitly.
- An engine file in `cpp/`, **even if only one comment is changed**, changes the "engine fingerprint"; a running training job then cannot be resumed on this code, and no switch bypasses this.
- Modules, test files and command-line arguments are not renamed casually: the cluster job scripts and the local evaluation scripts call them by path.

## 5. How we confirmed nothing was broken

- Before the cleanup, a baseline was recorded: 91 C++ tests, 1,586 Python tests passed / 430 skipped, and 20,000 random deals for each of three kinds.
  All 430 skips have reasons: 401 need a CUDA GPU, 28 can only run on Linux, and 1 lacks OpenGuanDan.
- A separate "fingerprint comparison" was also made (`.work/reorg-2026-11-29/harness/run.sh`, about 55 seconds): the final weights and all metrics of two small CPU training runs,
  the scores and chosen plays on 200 decisions each from six real archives (M1, B8, B11, the old main line u99200, the widened u35588, the new recipe u7316), and the head-to-head result of one fixed set of deals.
  After the cleanup all nine fingerprints were bit-for-bit identical to those before.
- After the cleanup: 1,621 Python tests passed / 430 skipped; every original result was unchanged, and the extra 35 are newly added tests; the lint and the documentation check both passed.
- The engine fingerprint `83392eef...` did not change and matches the source packaged for job 23390.
- The code changes were reviewed item by item in two rounds by a model that had not taken part in the changes; no problem affecting the queued job or the standard evaluation was found, and the small issues the review pointed out were fixed (see commit `df3ccec`).
- Finally, a model that had not taken part walked through "can a newcomer given a task find the answer by following the documents" again (five tasks) and checked consistency between documents and between documents and code,
  found 23 inconsistencies and a number of sentences the owner could not understand; these were fixed in the last commit.

**Not verified:** every path that executes only on a CUDA GPU. This Mac cannot run them, and the cluster job scripts run a CUDA consistency test by themselves before training starts.
Resuming an old job with this new code requires `--allow-source-change` as before, because the source fingerprint has changed; job 23390 uses its own packaged source and is unaffected.

## 6. Deliberately not done, and why

| Not done | Reason |
|---|---|
| Renaming or splitting into directories the 23 files starting with `history_` in `train/` | Archives contain no code paths, so renaming would not invalidate them; but the cluster job scripts, the local evaluation scripts and dozens of imports call them by path, so a pile of compatibility shims would be needed for only a slightly nicer directory. The structure is explained in each directory's README instead |
| Sorting the roughly 100 test files in `tests/` into subdirectories | Cluster job scripts name some of these tests by file path and run them before training starts; after a move, a re-packaged source would fail at the pre-training check |
| Deleting the various switches left over from experiments | Which switches the October training runs actually used is recorded on a disk that is not currently connected, so we cannot confirm which switches are required to load old archives |
| Splitting the "assemble the record" code in the main training loop into separate functions | Tried: the result was two functions with 35 parameters each, 150 more lines of code, and harder to read, so it was reverted; only a test that fixes the record field order was kept |
| Merging the duplicated deal-setup code in the two DanLM evaluation programs | It would save only a few dozen lines but would touch the project's main "ruler" |

## 7. Problems found during the cleanup but not touched

These need the owner's decision or are outside the scope of this cleanup.

**The rules document and the engine disagree** (`docs/RULES.md` is the acceptance standard; the owner decides which side is right):

1. `RULES.md` mentions a setting `ui_count_visibility`, which does not exist in the code.
2. The settings `pass_a_requires_owner` and `shuffle_limit` in `config.h` are never read by the engine; `RULES.md` describes them as rules in effect.
3. `RULES.md` gives two versions for `a_fail_reset_level` (one says 2, the other gives the value the code actually uses).
4. One line in `RULES.md` still says wild-card rank announcement is "not simulated", although it is already supported.
5. The deal-state hash does not include the random-number state or the step count.
6. `first_leader` cannot be set from the Python side, so `fixed_first_leader` has no effect in Python.

**Cluster job scripts** (in `.work/`, in use by job 23390, so not touched):

1. The short-run check script's description says it "does not resubmit automatically", but it does resubmit at the time limit.
2. If the first segment retries because MPS failed to start, it adds the "who leads the next trick" prediction head early and skips its test.
3. `poll.sh` prints a metric that does not exist.
4. Resubmitting right after a sync failure publishes an unverified archive on the compute node as the official archive.
5. Old archives in the cluster home directory are not cleaned up; one round of runs takes about 240 GB.

**Evaluation:**

1. There is no switch in the existing evaluation commands for re-evaluating archives from before November 29 under the old rules (only `--wild-usage`).
   This time only a warning was added (see section 2) and no switch: evaluating an old archive with the current code gives its score under the new action set, which cannot be compared directly with its earlier score.
2. When `eval.paired` pairs two result sets, it does not check that the source fingerprints and action-set settings match on both sides.
3. The Botzone NumPy player supports none of the models from November 17 on, so new models currently have no route onto Botzone.
   Its "supported or not" check is also incomplete: a few older-style models with a width or layer count different from the default pass the check and fail only when actually playing.

**Gaps in the record:**

1. The archive `.work/lineage/` collected only the old main line and stops at u99200 (October 17). Several of the strongest archives are scattered across different experiment directories, some with three copies.
2. For the "separate fusion + habit" experiment of October 18 to 20, four of six training runs finished, but no file records the evaluation results.
3. Of the 461 `.work/` paths mentioned in the reports, 253 no longer exist on this machine.
4. The repository is public; 37 committed historical data files (mostly JSON) contain personal home-directory paths from this machine. These are historical receipts and were not changed.
5. Two committed data files exceed 1 MB (`data/back-return-2026-11-29/raw-rounds.jsonl.gz` at 2.2 MB, `data/filtered-identity-oracle-2026-11-15.json` at 1.1 MB).
   At the current pace, committing raw game records will keep making the repository larger.

## 8. A mistake during the process

During the cleanup, a model was asked to correct outdated section numbers in comments in two header files under `cpp/`. The engine fingerprint is computed over the original file contents, comments included,
so the fingerprint changed: committed as it was, the archives of job 23390 could not have been resumed on this code. Another model, which was writing the training guide, noticed this,
and both edits were reverted before the commit; the engine fingerprint check came out correct. This is now written into the rules in `AGENTS.md`.

## 9. Commits and materials involved

Commits (all on `main`, based on `53f0030`): `c4a2259` (document moves and link fixes), `2352c84` (tools), `c2cbe97` (overwrite protection and the seven small defects),
`a3e085a` (document rewrites), `e276ca9` (the two structural changes), `df3ccec` (fixes after review), and the final commit that includes this record
(document consistency fixes, `make_slim.py`, the evaluation warning, the output location of `probe_rules.py`).

The raw reports of the five inspections, the baseline, the fingerprint-comparison tool and the two review reports are in `.work/reorg-2026-11-29/` on this machine (not committed).

## 10. The owner's decisions on the six "rules document and engine disagree" items of section 7 (evening of November 29)

Section 7 is the record as of the cleanup and is kept unchanged. Below are the owner's decisions, given one by one afterwards, and what was done.

| No. | Decision | Action |
|---|---|---|
| 1 | Announcing the card count only matters when playing against humans, and the number of cards left is public information anyway; change the document, no setting needed | `RULES.md` changed: O7 states this is a UI convention and the engine has no matching setting |
| 2 | "Passing A counts only if the deal where you play your own A is won" is the rule already, and the two settings nobody reads should be deleted | **Not yet deleted.** Deleting them means changing `config.h`, which would change the engine fingerprint and make job 23390 impossible to resume, so it waits until no job needs resuming. `RULES.md` already states: the condition for passing A is fixed in the engine; OpenGuanDan's "decide the winner after 50 attempts" is not simulated |
| 3 | A reset simply goes back to level 2; change the document | `RULES.md` changed: `a_fail_reset_level = 0`, noting that this value is a rank index and 0 corresponds to level 2 |
| 4 | Since November 29 the wild card may already be announced as a low card; change the document | That line in `RULES.md` changed to "simulated since November 29". I also looked, using the first 400 deals of the standard deal set (800 rounds), at the adapter's old fallback: it triggered 0 times. DanLM rarely announces the wild card low, so this shows only that the fallback is not triggered by mistake, and does not prove every way of announcing it matches |
| 5 | As suggested, no code change | Not changed. `STATE_SPEC.md` now states the hash does not include the random-number state or the step count |
| 6 | Does not affect training; handle as suggested | `first_leader` is now exposed in the Python interface (`gd.FirstLeader.Random` / `Fixed`), with a test added. `python/bindings.cpp` is not counted in the engine fingerprint; after the change the fingerprint was checked and had not changed |

Deleting the settings in item 2 is recorded as a to-do in section 6 of `docs/STATUS.md`. The remaining problems in section 7 (cluster job scripts, evaluation, gaps in the record) are unchanged and still await the owner's decision.

## 11. The five cluster job script problems: the owner's decisions and actions (late night of November 29)

| Problem | Decision | Action |
|---|---|---|
| Old archives in the home directory are never cleaned up | Clean up; keep one per 100 million decisions; save a copy of the kept ones to an external drive | Checked read-only once at 23:31 on November 29: home directory 1.0 TB, 699 GB used, of which the training directory is 689 GB (old main line 289 GB, widened 229 GB, two league branches 77 GB, new recipe 46 GB, small October experiments about 48 GB). Nothing was deleted yet, pending the owner's confirmation of the list. **The cleanup was done in the early hours of November 30 as the owner confirmed; see the end of this section** |
| Resubmitting after a sync failure writes unverified archives back to the home directory | Fix | Fixed in the script template for the next round: pause the sync at the start, and write to the home directory only after the starting archive passes verification |
| When the first segment retries after an MPS error, it adds the "who leads the next trick" prediction head early | Fix | Fixed in the template: the retry keeps this segment's original parameters. The first-segment script of job 23390 was fixed at submission time and cannot be changed; it is triggered only if the first-segment training process crashes on MPS, so after the first segment finishes, check the log for `retry without MPS` |
| The short-run check script's description and behavior disagree | Fix | Automatic resubmission removed from the template |
| `poll.sh` prints a metric that does not exist | Fix | Changed (both the copy the current job uses locally and the template) |

The template is in `.work/velocity-kit-next-2026-11-30/` on this machine (not committed; it contains an explanation). It has not run on the cluster, so run a short check before using it next time.
The script set used when job 23390 was submitted was left as it was, and nothing was uploaded to the cluster: the risk of swapping scripts midway is greater than the problems themselves.

**Cleanup result (done around 00:20 on November 30).** The rule is: for each training line, keep the nearest archive to every 100 million decisions, plus the latest one.

| | Files | Size |
|---|---:|---:|
| Per-update archives on the cluster before cleanup | 3,130 | 607.5 GiB |
| Kept (kept on the cluster, with a copy on the external drive) | 285 | 53.1 GiB |
| Deleted | 2,845 | 554.4 GiB |

The order was: first download the 285 kept files to the external drive `/Volumes/ExternalSSD/GuanZero-checkpoints/` and compare checksums one by one (all 285 matched),
and the deletion script first only listed and deleted nothing until the count and size matched. The `latest.pt`, `archive/`, logs and metrics of each training line were not touched,
and the job 23390 directory was not touched. Free space in the home directory went from 326 GB to 723 GB. The lists and checksums are in `.work/reorg-2026-11-29/` on this machine (`cluster-keep.txt`, `cluster-delete.txt`, `cluster-keep.sha256`).

This cleanup has to be done after every round of runs from now on; the training scripts themselves still do not clean the home directory automatically.
