# Documentation map

Start with [../AGENTS.md](../AGENTS.md) for shared project rules. Use this map
to pick the documents your task needs.
Updated December 13, 2026.

## Living documents (kept true to today's code and state)

| Document | Read it when |
|---|---|
| [STATUS.md](STATUS.en.md) | When the task depends on training, evaluation results, project direction, or running jobs. |
| [GLOSSARY.md](GLOSSARY.en.md) | A term in the status page or a report is unclear. 术语对照表 |
| [topics/](topics/) | You need today's answer on one subject before opening dated reports: [history use](topics/history-use.en.md), [training speed](topics/speed.en.md), [action set and Botzone](topics/action-set-and-botzone.en.md), [deal luck and playing strength](topics/deal-luck-and-strength.en.md), [critic and advantage estimates](topics/critic-and-advantage.en.md) |
| [TRAINING.md](TRAINING.md) | Setting up, launching or checking a run, resuming, finding checkpoints, evaluating a checkpoint |
| [DESIGN.md](DESIGN.md) | Changing what is trained or how it is evaluated: the research boundary and the current model |
| [RULES.md](RULES.md) | Before any change under `cpp/`: the engine's acceptance standard |
| [STATE_SPEC.md](STATE_SPEC.md), [MOVEGEN_SPEC.md](MOVEGEN_SPEC.md), [PY_API.md](PY_API.md) | Working on engine state, move generation or the Python bindings |
| [reports/README.md](reports/README.en.md) | Looking for the evidence behind a claim: every dated report, by topic, newest first, tagged |

Code directories carry their own maps: [train](../train/README.md),
[eval](../eval/README.md), [tests](../tests/README.md),
[bench](../bench/README.md), [scripts](../scripts/README.md),
[play](../play/README.md).

## Evidence and history (true when written; not maintained)

| Location | What it holds |
|---|---|
| [reports/](reports/README.en.md) | One Markdown file per experiment, plan or review, named `<topic>-YYYY-MM-DD.md`. Data files in `reports/data/`, figures in `reports/assets/` |
| [archive/](archive/) | Trackers and logs of finished stages: [STATUS_HISTORY](archive/STATUS_HISTORY.en.md) (earlier status pages), [TRAINING_EVIDENCE](archive/TRAINING_EVIDENCE.md) (dated training notes moved out of the guide), [STAGE_C_TODO](archive/STAGE_C_TODO.md) (T0–T8 milestones), [PERF_TODO](archive/PERF_TODO.md), [COMPUTE_GUIDE](archive/COMPUTE_GUIDE.md), [M0](archive/M0_TODO.md), [M1](archive/M1_TODO.md), [M2](archive/M2_TODO.md), [Stage B](archive/STAGE_B_TODO.md), [WORK_LOG](archive/WORK_LOG.md). Their "TODO" names are historical; none is an active queue |
| [ogd_parity_probes.md](ogd_parity_probes.md), [ogd_profile_findings.md](ogd_profile_findings.md) | Evidence for the OpenGuanDan rule profile; cited by the engine config and `eval/ogd_adapter/` |
| [assets/](assets/) | Figures used by the root README |

Scripts deleted in the November 29 cleanup are still readable with
`git show 767f7f9:<path>` ([record](reports/code-cleanup-2026-11-29.en.md)).
Reports may point into ignored `.work/` directories that exist only on the
original checkout, and many of those from September and October are gone;
that does not invalidate the report, but it prevents re-checking its
artifacts.

## Languages

Documents written in Chinese (`STATUS.md`, `GLOSSARY.md`, `topics/`, the
report index, most reports, the archive) each have an English twin named
`NAME.en.md` next to them; both open with a link to the other. Guides,
specifications and code READMEs are English only.

## Keeping this tree usable

The rules are in [../AGENTS.md](../AGENTS.md) ("Keeping documentation
usable"). In short: rewrite `STATUS.md` in place; a report file plus one tagged index
line for a result that changes a decision, a dated paragraph on the topic page
for a smaller probe; never rewrite old reports; `python scripts/check_docs.py` must pass.

## How to resolve a disagreement

The user's current task and authorized scope guide the work. Shared agent
rules and the owning specification define the baseline contract. Actual code
and tests establish implementation; dated reports establish measured results.
A newer proposal does not supersede the contract merely by being newer. Check
a report's explicit approval/scope before using an exception. If the docs and
code disagree, investigate and record the discrepancy rather than silently
selecting a convenient interpretation.
