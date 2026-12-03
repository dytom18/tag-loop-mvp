# Continuous classification and independent training

> For agentic workers: use executing-plans for root UI work and independent agents for the training view and portable model backend. User approved the flow in chat and explicitly requested direct implementation.

**Goal:** Upload, classify, review and export in one continuous workspace; isolate model training and provide reusable inference packages.

**Architecture:** Keep Vue 3 and existing Flask/BGE interfaces. A classification workspace embeds upload/setup or the current batch review with a persistent three-step indicator. Training is a separate top-level view. Reuse existing inference bundle validation and add independent runtime/HTTP download instead of inventing another model format.

**Tech Stack:** Vue 3, Vite, Vitest, Flask, FastAPI, Python unittest, Playwright.

**Spec:** Approved conversation on 2026-12-02: daily workflow together, training separate, exported models usable in other projects; CRM walkthrough plus regression; no real training and no pilot-package changes.

## Global constraints
- Preserve existing dirty checkout and business data. Work in place on codex/pilot-delivery; an empty worktree would omit the current uncommitted Vue migration. No commit requested.
- Do not call real training, rebuild pilot archives, overwrite trained models, or change model weights.
- Reuse request isolation, bulk eligibility, review reasons, policy version checks and audit logs.
- Portable models include required runtime and instructions; distinguish classification from reason generation and dependencies.
- Use plain Chinese product copy and existing restrained blue/white visual language.

## Review focus
- First-use policy setup must return to the same flow without losing selected library.
- Rapid library/batch switch must not show old batch or overwrite drafts.
- Export must not look final before all rows are confirmed and result saved.
- Training view must never start a job on entry or library switch.
- Export packages must load outside the repository, exclude business samples, and reject missing/incompatible models.

### Task 1: Portable inference packages (backend agent)
Files: tools/package_setfit.py, src/services/inference_service.py, src/services/bge_service.py, src/app.py, export helper and focused tests as needed.
- [x] Add failing tests for export status, missing models, package manifest/runtime and exclusion of samples.
- [x] Implement GET /api/models/export/status?knowledge_base=... and GET /api/models/export?knowledge_base=...&model_version=...&rule_version=...&kind=classification|reason, proxying BGE service.
- [x] Bundle runnable Python/HTTP inference code, dependencies, metadata and sample request. Full reason export includes required base or reports a concrete limitation without claiming an adapter alone is standalone.
- [x] Run focused Python tests and independent-runtime checks without training.

### Task 2: Separate training (training-view agent)
Files: frontend/src/views/TrainingView.vue, KnowledgeView.vue, frontend/tests/training.test.js.
- [x] Write and observe failing tests for no implicit training, explicit current-library job submission and stale response isolation.
- [x] Move training and historical sample import to TrainingView; leave policy/rule setup in KnowledgeView, supporting embedded setup.
- [x] Show trained-model status and downloads, with accurate dependency and grade/reason descriptions.
- [x] Run focused Vitest checks.

### Task 3: Continuous daily workspace (root)
Files: App.vue, HomeView.vue, ReviewView.vue, new ClassificationView.vue, stores/workspace.js, CSS, workflow tests.
- [x] Write failing workflow tests: one daily nav, training separate, upload opens batch within same workspace, inline policy setup, final download gating.
- [x] Implement three stages: upload/check, classify/review, save/download; keep review queue and details inline with current batch summary.
- [x] Keep old home/review/model links compatible; reopening a batch selects its own library.
- [x] Keep partial CSV explicitly labelled, add final result action after save, retain safety checks under completed records.
- [x] Update README and plain-language usage/training instructions for new navigation and portable exports.

### Task 4: Verification and observed walkthrough
- [x] Frontend full tests/build; Python regression suite (mock training only).
- [x] Restart development services, use existing CRM policy and CSV in browser for two periods; confirm review/export/reuse and training separation; record all training POSTs and require zero.
- [x] Check protected model and pilot archive hashes against pre-change snapshot.
- [x] Fresh independent code review, address material findings, record evidence and limitations.

Evidence: tmp/continuous-flow-20261202/验收说明.txt. Frontend39; backend169 (1 real-training skip); CRM4+5; 76 protected hashes unchanged. Review fixes: normalize daily navigation, show reviewed rows for completed batches, ignore stale import navigation, explicit-only training, Windows verified-copy package publication. No commits or pilot archive builds.
