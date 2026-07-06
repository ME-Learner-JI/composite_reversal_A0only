# Phase5d Single-Layup C9 Scaling And Transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build server-run diagnostics for phase5d single-layup A0-only full_C9 scaling, split auditing, single-target probes, target parameterizations, and transfer design.

**Architecture:** Reuse phase5c data loading, features, models, and metrics. Add focused phase5d utilities and thin CLI scripts that write resumable CSV/JSON/Markdown outputs under `outputs/phase5d_single_layup_C9_scaling_and_transfer`.

**Tech Stack:** Python, NumPy, scikit-learn where available, PyTorch for A0PolarFourierNet, unittest.

---

### Task 1: Phase5d Utilities And Tests

**Files:**
- Create: `phase5d_single_layup_utils.py`
- Create: `tests/test_phase5d_single_layup_C9.py`

- [x] **Step 1: Write failing tests**

Tests cover split OOD detection, stratified interpolation split, C9 combination targets, D6 standardization, learning curve row generation, single-target helpers, multi-layup smoke shapes, and report builder behavior.

- [x] **Step 2: Run tests and verify missing module failure**

Run: `py -m unittest tests.test_phase5d_single_layup_C9`

- [x] **Step 3: Implement utilities**

Implement CSV/JSON helpers, split distribution summaries, overlap/OOD scoring, stratified split creation, feature input stacking, target combination helpers, standardized D6 loss utilities, and multi-layup smoke metadata.

- [ ] **Step 4: Run tests and verify pass**

Run: `py -m unittest tests.test_phase5d_single_layup_C9`

### Task 2: Split Audit CLI

**Files:**
- Create: `audit_phase5c_stiffness_grouped_split.py`

- [ ] **Step 1: Implement audit CLI**

Read phase5c data/splits, summarize train/val/test Cij quantiles, flag train/test non-overlap, write `split_audit_report.md/json`, `split_distribution.csv`, and a new `stiffness_stratified_interpolation_70_15_15` split.

- [ ] **Step 2: Smoke test with mock data**

Run the unit test and a small script-level import check.

### Task 3: Learning Curve CLI

**Files:**
- Create: `run_phase5d_learning_curve.py`

- [ ] **Step 1: Implement learning curves**

Train requested model/input/split combinations for train sizes 500/1000/1500/2100 where available, write `learning_curve_results.csv` and report.

### Task 4: C9 Models, Probes, Parameterization

**Files:**
- Create: `run_phase5d_C9_models.py`

- [ ] **Step 1: Implement model families**

Support ridge, kernel ridge, PLS, ExtraTrees, and A0PolarFourierNet with inputs raw_k, derivatives, anisotropy, and combined_all.

- [ ] **Step 2: Implement single-target probes**

Train C12/C13/C22/C23/C33 individual targets across splits and inputs.

- [ ] **Step 3: Implement target parameterizations**

Emit direct_C9, C9_plus_combinations, and hybrid_physics_C9 rows.

### Task 5: Report Builder

**Files:**
- Create: `build_phase5d_report.py`

- [ ] **Step 1: Aggregate all outputs**

Write `phase5d_report.md/json`, recommend 10000 generation only if learning curve shows continuing weak R2 gains, and write `multi_layup_transfer_design.md` plus `multi_layup_smoke_report.json`.

### Task 6: Verification And Git Sync

**Files:**
- Modified/new files above.

- [ ] **Step 1: Run verification**

Run: `py -m unittest tests.test_phase5d_single_layup_C9 tests.test_phase5c_single_layup_A0 tests.test_phase5_A0_only`

- [ ] **Step 2: Commit and push**

Create/switch phase5d branch, stage only intended code/test/docs, commit, and push to `origin` if network/auth allows.
