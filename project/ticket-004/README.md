# Ticket 004: Add goal.yaml for governed Python release lifecycle (#6)

- **ID**: ticket-004
- **Owner**: unresolved:human
- **Status**: IN_PROGRESS
- **Workflow state**: EDIT
- **Created**: 2026-12-08

## Goal and scope

Resolve wellmanifest/python finding PYTHON-GOAL-001 by adding canonical goal.yaml configuring governance.delivery.require_goal_a, versioning.files synchronization, and strategies.python publishing. Scoped to `goal.yaml` under the `governance` workstream (`project/ticket-004/intent.json`, `#6`).

## Acceptance criteria

- [x] AC-01: Canonical `goal.yaml` added with `governance.delivery.require_goal_a: true`, `versioning.files`, and `strategies.python` publishing configuration.
- [x] AC-02: `wellman.python_pack_checker.check_python_pack` reports 0 `PYTHON-GOAL-*` findings and governance checks pass (`GOV-PASS`).

## Tracking boundary

This directory contains the minimal reviewed intent. Optional participant prose
and raw command logs are not required delivery output.

<!-- ticket-radar:start -->
## Ticket Radar

Initial planned-scope estimate; advisory only, not execution or merge approval.

| Measure | Initial assessment |
| --- | --- |
| Impact score | 48/100 |
| Complexity | M |
| Estimated effort | 48 min |
| Planning budget | 30 min |
| Split recommended | yes |

Diagnostics: RADAR-ACCEPTANCE-MISSING, RADAR-BUDGET-EXCEEDED.
<!-- ticket-radar:end -->
