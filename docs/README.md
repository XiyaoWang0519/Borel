# Documentation map

[Current status](STATUS.md) · [Topic pages](topics/) · [Experiment index](reports/README.md) · [Data and figures](#evidence-and-history-dated-records) · [Filing rules](#keeping-this-tree-usable) · [Shared instructions](../AGENTS.md)

Updated December 29, 2026. Follow the correction links in the index before
citing a result. The [Chinese checklist](reports/README.md#怎样维护这份索引)
covers day-to-day filing.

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
| [reports/README.md](reports/README.md) | Looking for the evidence behind a claim: dated records, newest first within each subsection, with status tags and corrections |

Code directories have their own maps. See [train](../train/README.md),
[training performance options](../train/PERFORMANCE.md),
[eval](../eval/README.md), [tests](../tests/README.md),
[bench](../bench/README.md), [scripts](../scripts/README.md),
[play](../play/README.md).

## Evidence and history (dated records)

| Looking for | Where it lives |
|---|---|
| A plan, experiment, review or correction | [Reports by subject](reports/README.md). Start with the [December 26 recheck](reports/recheck-2026-12-26.md) for early work and follow its [original numbering](reports/data/recheck-2026-12-26/corrections.md). |
| Measurements, inputs for a recheck and experiment-specific scripts | [reports/data/](reports/data/). A study with several files has one dated directory. [Reproduction example](reports/data/recheck-2026-12-26/README.md). |
| Experiment figures | [reports/assets/](reports/assets/). Look up their source by the same base name or use the inventory below. |
| Borel 2 milestones | [Design](reports/borel2-design-2026-12-18.md) · [Colab rehearsal](reports/borel2-colab-2026-12-20.md) · [Recipe comparison](reports/borel2-recipe-2026-12-26.md) · [Formal evaluations](topics/deal-luck-and-strength.md#borel-2-正式评测到-u16120). |
| Earlier status, training and speed | [Status history](archive/STATUS_HISTORY.md) · [Training evidence](archive/TRAINING_EVIDENCE.md) · [Speed history](archive/SPEED_HISTORY.md). |
| Completed milestones and old logs | [M0](archive/M0_TODO.md) · [M1](archive/M1_TODO.md) · [M2](archive/M2_TODO.md) · [Stage B](archive/STAGE_B_TODO.md) · [T0–T8](archive/STAGE_C_TODO.md) · [Performance](archive/PERF_TODO.md) · [Compute](archive/COMPUTE_GUIDE.md) · [Work log](archive/WORK_LOG.md). All are historical. |
| OpenGuanDan rule evidence | [Parity probes](OGD_PARITY_PROBES.md) · [Rule profile](OGD_RULE_PROFILE.md). The [old profile path](ogd_profile_findings.md) remains a symlink for the reference in a header that affects checkpoint compatibility. |

From the repository root, list the dated files and directories with their
file counts and referring documents. This tab-separated inventory comes from
the current links. It includes new, unignored files before staging.

```sh
python scripts/check_docs.py --list-evidence
python scripts/check_docs.py --list-evidence | grep -iF 'borel2'
```

Scripts removed in the November 29 cleanup are readable with
`git show 767f7f9:<path>` ([record](reports/code-cleanup-2026-11-29.md)).

## Local evidence

The ignored `.work/` tree differs by machine. On the original checkout,
`python scripts/check_docs.py --check-work` also checks explicit local
Markdown links. It cannot find paths mentioned only in prose or verify the
contents of an archive. Some early runs have no surviving local originals.

On December 29, 2026 (Toronto), the operator checkout lacked seven linked
files. All seven were recovered from the original Mac checkout and an isolated
worktree that day. SHA-256 matched on both machines. The three test logs also
matched their migration records. These files remain local to the operator checkout.

| Study | Recovered files | Independent check |
|---|---|---|
| [Return trial](reports/back-return-trial-2026-11-29.md) | `raw-evidence.tar.gz`, `tests.log` | All 127 records in the [raw rounds](reports/data/back-return-trial-2026-11-29/) match the archive, including eight pilot cases. |
| [Table checks](reports/play-information-2026-11-29.md) | `native.log`, `fuzz.log` | Both lengths and hashes match the migration manifest. |
| [Public opponents](reports/theorem-public-opponents-2026-12-12.md) | `arena/README.md`, `replay-4000.zip` | The replay hash matches the original report. |
| [DanZero](topics/deal-luck-and-strength.md#theorem-对原版-danzero) | `danzero-4000.zip` | The archived JSON matches the [scores and version identifiers](reports/data/theorem-danzero-2026-12-12.json.gz). |

The [local inventory](../.work/docs-inventory-20261229/README.md#原件路径核对)
preserves the original scan. See `mac/recovery.tsv` beside it for the follow-up,
including directories and paths quoted in historical commands. The link check
does not cover these inline references.

## README artwork

The blue cover uses four rows of fifteen strings for the seats and ranks.
The benchmark uses the [final paired observations](reports/data/borel1-round-and-match-2026-12-22.json.gz)
and the intervals in the [report](reports/borel1-round-and-match-2026-12-22.md).
Both languages use Newsreader for Latin text and numbers and Noto Serif SC
for Chinese, including captions. The SVGs store outlines so the type survives
GitHub rendering. Keep the [live chart traces](assets/borel1-live-traces.svg),
[base glyphs](assets/live-glyphs.json) and [overrides](assets/borel2-glyphs.json)
in [assets/](assets/) with the current README art. [assets/archive/](assets/archive/)
holds retired banners, diagrams and plots. Check the [renderers](../scripts/README.md)
as well as both READMEs before moving a file.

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
  keep any filenames required by the experiment inside it. Link the file,
  folder or an entry point inside it from the matching report. For a shared
  or standalone measurement, choose its own dated name once and link the
  same copy from the relevant reports, topics or guides.

For example, [the search distillation report](reports/borel2-search-distillation-2026-12-26.md)
and [its data](reports/data/borel2-search-distillation-2026-12-26.json) share the
base name `borel2-search-distillation-2026-12-26`.

## Keeping this tree usable

Follow the [shared standards](../AGENTS.md#keeping-documentation-usable)
and [naming rules](#document-names). Keep one home for each answer.

| When | File the change here |
|---|---|
| Starting a study | Keep commands, logs, raw runs and checkpoints together under `.work/<subject>-YYYYMMDD/` or in the existing run directory. Keep live paths intact. A local `REPORT.md` can point back to the tracked result. |
| Learning something small | Add a dated finding with uncertainty and an evidence link to the relevant [topic](topics/). Routine debugging needs no report. |
| Changing a decision or conclusion, or proposing work the owner will act on | Write a dated report. Link the evidence, add one [index entry](reports/README.md#怎样维护这份索引) and update the relevant topic. Clearly identify plans, failures, exclusions and negative results. |
| Updating the project | Date live observations in [STATUS.md](STATUS.md). Move superseded state to [history](archive/STATUS_HISTORY.md). Change instructions in the owning guide. |
| Correcting a finding | Preserve the original. Link a dated correction from its index entry, change the summary or status as needed, and update the current answer. |

Before committing, check that a reader can identify the inputs, effective
settings, comparison, result and limits. Commit the smallest shareable
evidence that lets them check the claim. Use relative Markdown links for
required inputs, including local ones. Mark local-only or missing inputs
next to the claim. Follow the [run protections](TRAINING.md#formal-run-handoff)
for live files. Never remove local records as part of routine filing.

Run `python scripts/check_docs.py` and review the staged files together.
The checker verifies structure, links and evidence placement. Recompute
important figures from the evidence when publishing or correcting them.

## How to resolve a disagreement

The user's current task and authorized scope guide the work. Shared agent
rules and the owning specification define the baseline contract. Actual code
and tests establish implementation; dated reports establish measured results.
A newer proposal does not supersede the contract merely by being newer. Check
a report's explicit approval/scope before using an exception. If the docs and
code disagree, investigate and record the discrepancy rather than silently
selecting a convenient interpretation.
