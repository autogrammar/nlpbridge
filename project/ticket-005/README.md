# Ticket 005: Add python/** to application.ownedPaths in governance manifest (#8)

- **ID**: ticket-005
- **Owner**: unresolved:human
- **Status**: IN_PROGRESS
- **Workflow state**: EDIT
- **Created**: 2026-12-08

## Goal and scope

Extend `coordination.workstreams.application.ownedPaths` in `.governance/manifest.json` with `python/**` so application tickets can update `python/nlbridge/cli.py` and resolve `PYTHON-DIST-002` (closes #8).

## Acceptance criteria

- [x] AC-01: `.governance/manifest.json` declares `python/**` under `coordination.workstreams.application.ownedPaths` while preserving `manifest.base.json` extension rules.
- [x] AC-02: `work_start_check.py --workstream application --path python/nlbridge/cli.py` exits `0` and `./project/governance-check.sh` passes.

## Tracking boundary

This directory contains the minimal reviewed intent. Optional participant prose
and raw command logs are not required delivery output.
