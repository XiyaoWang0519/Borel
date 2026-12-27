# Documentation map

Start with [../AGENTS.md](../AGENTS.md) for shared project rules. Use this map
to pick the documents your task needs.
Updated December 27, 2026.

For current findings, start with the [topic pages](topics/). For a specific
experiment, [browse or filter the report index](reports/README.md) and
follow any correction linked at the end of its entry.

Borel 1 is complete. See the [final head-to-head benchmark](reports/borel1-round-and-match-2026-12-22.md)
and [current ladder entry](STATUS.md). For Borel 2, start with
[the architecture](DESIGN.md#1-summary), [formal training](TRAINING.md#3-the-live-recipe),
[handoff checks](TRAINING.md#formal-run-handoff) and [evaluation milestones](TRAINING.md#borel-2-live-figure).
For Borel 3 see [the reference model](../train/README.md#borel-3-reference)
and [GPU checks](TRAINING.md#borel-3-reference-and-gpu-checks).

## Living documents (kept true to today's code and state)

| Document | Read it when |
|---|---|
| [STATUS.md](STATUS.md) | When the task depends on training, evaluation results, project direction, or running jobs. |
| [GLOSSARY.md](GLOSSARY.md) | A term in the status page or a report is unclear. 术语对照表 |
| [topics/](topics/) | You need today's answer on one subject before opening dated reports: [history use](topics/history-use.md), [training speed](topics/training-speed.md), [action set and Botzone](topics/action-set-and-botzone.md), [deal luck and playing strength](topics/deal-luck-and-strength.md), [critic and advantage estimates](topics/critic-and-advantage.md) |
| [TRAINING.md](TRAINING.md) | Setting up, launching or checking a run, resuming, finding checkpoints, evaluating a checkpoint |
| [DESIGN.md](DESIGN.md) | Changing what is trained or how it is evaluated: the research boundary and the current model |
| [RULES.md](RULES.md) | Before any change under `cpp/`: the engine's acceptance standard |
| [STATE_SPEC.md](STATE_SPEC.md), [MOVEGEN_SPEC.md](MOVEGEN_SPEC.md), [PY_API.md](PY_API.md) | Working on engine state, move generation or the Python bindings |
| [reports/README.md](reports/README.md) | Looking for the evidence behind a claim: every dated report, by topic, newest first, tagged |

Code directories have their own maps. See [train](../train/README.md),
[training performance options](../train/PERFORMANCE.md),
[eval](../eval/README.md), [tests](../tests/README.md),
[bench](../bench/README.md), [scripts](../scripts/README.md),
[play](../play/README.md).

## Evidence and history (dated records)

| Location | What it holds |
|---|---|
| [Borel 2 design and training plan](reports/borel2-design-2026-12-18.md) | December 18 design decisions, planned training losses and validation. See the operator guide for the existing trainer. |
| [Borel 2 Colab rehearsal](reports/borel2-colab-2026-12-20.md) | CUDA checks, the measured training recipe, restart tests, memory use with historical opponents and the reproducible launch kit. |
| [Borel 2 recipe comparison](reports/borel2-recipe-2026-12-26.md) | Timed runs, paired games and the settings recorded by the formal run. |
| [Speed history](archive/SPEED_HISTORY.md) | Earlier benchmarks, hardware comparisons and retired optimizations. See [training speed](topics/training-speed.md) for current findings. |
| [reports/](reports/README.md) | Dated results, plans and reviews. See [naming](#document-names) for reports and supporting files. |
| [archive/](archive/) | Trackers and logs of finished stages: [STATUS_HISTORY](archive/STATUS_HISTORY.md) (earlier status pages), [TRAINING_EVIDENCE](archive/TRAINING_EVIDENCE.md) (dated training notes moved out of the guide), [STAGE_C_TODO](archive/STAGE_C_TODO.md) (T0–T8 milestones), [PERF_TODO](archive/PERF_TODO.md), [COMPUTE_GUIDE](archive/COMPUTE_GUIDE.md), [M0](archive/M0_TODO.md), [M1](archive/M1_TODO.md), [M2](archive/M2_TODO.md), [Stage B](archive/STAGE_B_TODO.md), [WORK_LOG](archive/WORK_LOG.md). Their "TODO" names are historical; none is an active queue |
| [OGD_PARITY_PROBES.md](OGD_PARITY_PROBES.md), [OGD_RULE_PROFILE.md](OGD_RULE_PROFILE.md) | OpenGuanDan rule evidence. The old profile path is a symlink for the reference in the engine header, whose contents determine checkpoint compatibility. |
| [assets/](assets/) | Figures used by the root README |

Scripts deleted in the November 29 cleanup are still readable with
`git show 767f7f9:<path>` ([record](reports/code-cleanup-2026-11-29.md)).
Reports may point into ignored `.work/` directories that exist only on the
original checkout, and many of those from September and October are gone;
that does not invalidate the report, but it prevents re-checking its
artifacts.

Use `python scripts/check_docs.py --check-work` to check explicit Markdown
links to local evidence on that machine. On December 27 the VPS lacked seven targets across the
[return trial](reports/back-return-trial-2026-11-29.md),
[table checks](reports/play-information-2026-11-29.md),
[opponent replays](reports/theorem-public-opponents-2026-12-12.md) and
[DanZero comparison](topics/deal-luck-and-strength.md). The archived summaries
remain available. Step-by-step reproduction requires the original local files.

## README artwork

The blue cover uses four rows of fifteen strings for the seats and ranks.
The benchmark uses the [final paired observations](reports/data/borel1-round-and-match-2026-12-22.json.gz)
and the intervals in the [report](reports/borel1-round-and-match-2026-12-22.md).
Both languages use Newsreader for Latin text and numbers and Noto Serif SC
for Chinese, including captions. The SVGs store outlines so the type survives
GitHub rendering. The live chart loads the matching overrides from
[borel2-glyphs.json](assets/borel2-glyphs.json) after the older glyph cache.
The original December 8 banner and Sketch progress assets are historical.

## Languages

`STATUS.md`, `GLOSSARY.md`, `topics/` and the report index use plain Chinese.
Guides, specifications and code READMEs are English. Each report has a clear
Chinese title in both the document and the index. The body can be in either language.

## Document names

- Use uppercase words joined by underscores for guides and archives
  (`TRAINING.md`, `SPEED_HISTORY.md`). Use lowercase words joined by hyphens
  for topics (`training-speed.md`). Keep dates out of both.
- Name a report `<model>-<subject>-YYYY-MM-DD.md` using the Toronto date
  shown in the index. Use a recognizable model name such as `sketch`, `lemma`,
  `theorem` or `borel2`. Omit it for shared work. Use `-02`, `-03`, etc.
  after the date for separate experiments on the same subject that day.
  Use Git for revisions. Avoid labels like `new`, `latest` and `v2-final`.
- Give data in `reports/data/` and figures in `reports/assets/` the same base
  name as the report. For several files, use a folder with that name and
  keep any filenames required by the experiment inside it. Standalone
  measurements linked from a topic or shared across studies can have their
  own dated name.

For example, [the search distillation report](reports/borel2-search-distillation-2026-12-26.md)
and [its data](reports/data/borel2-search-distillation-2026-12-26.json) share the
base name `borel2-search-distillation-2026-12-26`.

## Keeping this tree usable

Use the [shared principles](../AGENTS.md#keeping-documentation-usable).
Choose the smallest update that lets the next reader understand the finding.

- **Current state** — Update the relevant section of [STATUS.md](STATUS.md)
  in place. Date changing claims and move outdated status to
  [the history](archive/STATUS_HISTORY.md).
- **Research** — Keep the current answer in [topics/](topics/). A small
  finding, including a negative one, can be a dated paragraph with the
  measurement, uncertainty and evidence link. Routine debugging needs no report.
- **Local evidence** — One folder such as `.work/<topic>-YYYYMMDD/` can
  hold the logs, checkpoints and commands for a study. A local `REPORT.md`
  can point to the tracked result without repeating it.
- **Decisions** — For results that change a decision or a topic's conclusion,
  or a plan the owner will act on, write a [dated report](#document-names).
  Label plans clearly. Add one tagged entry under the relevant topic in the
  [index](reports/README.md) and link from the topic page.
- **Corrections** — Link a dated correction from the affected index entry
  and update the current answer. Retag superseded reports in the index.
  Preserve the original record.

Use Markdown links for supporting files so `python scripts/check_docs.py`
can check them. The checker verifies structure and file references. Review
the evidence itself before drawing conclusions.

## How to resolve a disagreement

The user's current task and authorized scope guide the work. Shared agent
rules and the owning specification define the baseline contract. Actual code
and tests establish implementation; dated reports establish measured results.
A newer proposal does not supersede the contract merely by being newer. Check
a report's explicit approval/scope before using an exception. If the docs and
code disagree, investigate and record the discrepancy rather than silently
selecting a convenient interpretation.
