# Codex project configuration and research handoff

This directory configures Codex for this repository without duplicating
the Claude research record. [config.toml](config.toml) sets the
document-size budget for project instructions and enables subagent support.
The 13 native project-scoped agent definitions are in [agents/](agents/). Codex discovers
[AGENTS.md](../AGENTS.md) as the canonical guidance. Project config applies
when the repository is trusted; no trust, sandbox, credential, network,
model or approval setting is changed here. See the official
[configuration reference](https://developers.openai.com/codex/config-reference)
and [AGENTS.md discovery guide](https://developers.openai.com/codex/guides/agents-md).
The installed CLI is 0.167.0. Its read-only `codex features list` command
reports multi_agent as enabled. No new model session was launched.

## Start or resume research

1. Read [AGENTS.md](../AGENTS.md) and the
   [shared current resume point](../docs/research/README.md#current-resume-point--4-december-2026).
   All 13 native roles read the same index before their assigned work.
   The six-arm local investigation is complete, not an active training job.
2. Follow the [shared research index](../docs/research/README.md) to the
   [December 4 architectural audit](../docs/research/VJEPA2_ARCHITECTURAL_AUDIT_20261204.md).
   The audit integrates the Claude evidence ledger, current code review,
   original V-JEPA sources, live dataset hashes/headers and new split
   exposure check. The linked primary reports are the historical evidence.
3. Read [scientific standards](../docs/research/SCIENTIFIC_STANDARDS.md),
   [hypotheses](../docs/research/OPEN_QUESTIONS_AND_HYPOTHESES.md) and
   [roadmap](../docs/research/VALIDATION_ROADMAP.md) before proposing a run.
   Use the new audit's qualifications for proposed experiments.
4. If specialized research review or later execution is explicitly requested
   and supported by the client, use the native Codex roles below and the
   handoffs in [AGENT_WORKFLOW.md](../docs/research/AGENT_WORKFLOW.md).
5. Read the [execution follow-up](../docs/research/SPILL_GROUNDING_FOLLOWUP_20261204.md)
   for the latest approved scoped diagnostics and results. Preserve the
   original defaults and all scientific gates; the follow-up links the latest
   dual-polarity/depth and context-loss study, exact run artifacts, and the
   [explained three-page PDF](../reports/experiments/spill_windowed_jepa_comparison_20261204/research_summary_3pages_explained.pdf).
   Agent roles alone grant no permission to perform further experiments.

The project research record is shared by Codex and Claude. Keep one ledger,
one hypothesis register and one roadmap. Update them with artifact-backed
evidence after approved work; use links rather than copying results into
this folder. Do not import raw Claude logs or private user-level settings.

## Native Codex research team

The [official custom-agent format](https://developers.openai.com/codex/subagents)
uses one TOML file per role under `.codex/agents/`. Each role keeps the same
name as its Claude counterpart in [../.claude/agents/](../.claude/agents/).
The TOML supplies the native description, instructions and operating
boundaries; the detailed charter and research deliverable templates remain
shared, rather than maintaining two copies of the experiment history.
Current AGENTS and the latest verified audit take precedence over historical
starting-point claims in the Claude role descriptions.

| Agent | Purpose | Mode |
|---|---|---|
| [research-evidence-auditor](agents/research-evidence-auditor.toml) | Audit prior runs and primary artifacts | Read-only |
| [dataset-leakage-auditor](agents/dataset-leakage-auditor.toml) | Cohorts, duplicate/scene/event leakage and dataset support | Read-only |
| [contrastive-learning-scientist](agents/contrastive-learning-scientist.toml) | ViCo and trajectory objective hypotheses | Read-only |
| [thermal-localization-scientist](agents/thermal-localization-scientist.toml) | Thermal cues and attribution/localization measurement | Read-only |
| [literature-novelty-researcher](agents/literature-novelty-researcher.toml) | Primary literature verification and novelty | Read-only research/web |
| [experiment-designer](agents/experiment-designer.toml) | Falsifiable protocols | Read-only |
| [statistical-evaluation-reviewer](agents/statistical-evaluation-reviewer.toml) | Independence, uncertainty and evaluation validity | Read-only |
| [skeptical-scientific-reviewer](agents/skeptical-scientific-reviewer.toml) | Adversarial scientific review | Read-only |
| [weakly-supervised-methods-scout](agents/weakly-supervised-methods-scout.toml) | Find compatible published methods | Read-only research/web |
| [senior-software-engineer](agents/senior-software-engineer.toml) | Minimal implementation and approved tests | Explicit named protocol approval |
| [code-reviewer](agents/code-reviewer.toml) | Review authorized implementation | Read-only |
| [distributed-training-engineer](agents/distributed-training-engineer.toml) | Approved Slurm/DDP execution | Explicit named protocol, budget and code review |
| [results-validator](agents/results-validator.toml) | Validate completed run against its protocol | Read-only |

The parent/main session is Principal Investigator, not a fourteenth worker.
It delegates independent research reviews when requested, waits for their
outputs, resolves conflicting evidence, and writes consolidated research
documents. No subagent spawns another. Use the shared workflow's research
stages followed by the explicit approval gate. After authorization only:
engineer → code reviewer → training engineer → results validator →
statistical and skeptical review → PI synthesis.

### Use in Codex

Open a fresh project session if the current session does not discover newly
added definitions. From the repository root, request named agents, for example:

> Use research-evidence-auditor, dataset-leakage-auditor and
> thermal-localization-scientist to independently audit the current spill
> attention evidence. Wait for their findings and synthesize a report.
> Do not modify model code, run inference or start training.

The agent names carry through to the native role names, making this workflow
equivalent to the Claude team's role assignments. Available agents can be
scheduled in groups according to the client's concurrency limit. Definitions
do not start agents or experiments automatically. No new subagent model is
hard-coded: roles inherit the selected model and parent settings.

**Permission distinction:** Codex agents inherit their parent's sandbox and
approval configuration. The nine research roles and both execution-review
roles are instructed not to write or run experiments; this is a role
boundary, not a separate OS-level read-only sandbox. No permissions or
approval settings were loosened. Both execution roles independently require
the researcher's explicit scope before acting. The prior bounded diagnostic
series has completed. This handoff is documentation only; do not relaunch
training or assume historical GPU allocations are still live.

The 4 December handoff verification parsed all 13 role TOML files plus
config.toml, checked one-to-one Claude/Codex role parity and shared startup
references, verified 135 local links across the updated entry points and
shared documentation, and passed git diff --check. The earlier local CLI
reported multi-agent support enabled. These documentation checks do not
re-test native role discovery or claim a new model session, inference or
training run.
