# Windows full portable launcher plan

**Goal:** A separate Windows x64 ZIP and extracted folder that include CPython, app/ML dependencies, JEV, BGE and Qwen inference. Double click opens the browser after readiness. No training, no original pilot ZIP replacement.

**Approval:** User explicitly selected the full model variant. Qwen-vs-BGE was a question, not authorization to replace models. Preserve the verified model combination.

**Implementation choice:** Reuse the already installed relocatable CPython 3.12 base and exact ML packages, add missing web distributions from the app environment. Do not copy virtualenv launchers or absolute pyvenv.cfg. Isolated relative python312._pth controls imports. New portable launcher owns only its processes and refuses occupied ports from another installation. No Docker or recipient-side pip/npm/Python installation.

**Deliverables:** tools/build_portable_release.py; tools/portable_runtime.py; generated start/stop BAT files that call bundled Python directly; tests/test_portable_release.py; a new uniquely versioned full portable ZIP and clean extracted folder in dist. Source-only pilot archives remain byte-identical. No extra PowerShell launch scripts are needed.

**Data:** Copy public source/examples, full model bases and selected existing CRM demo inference weights, never source business DB, logs, training samples or virtualenv configs. Create a fresh local DB; seed only public demo policy/rules. Existing head gets an empty replay samples list to satisfy loader without exporting training rows.

**Tasks**
- [x] Tests RED: relative interpreter config; manifest integrity; no overwrite; launcher process ownership; repeated startup lock; failed stop preserves ownership; Chinese-path native model loading.
- [x] Implement isolated runtime and startup preflight, local process start/stop and browser readiness, useful startup failures.
- [x] Implement full inventory/manifest with exact dependency metadata and Python/model license files. Check source stability during copy and hash the staged files.
- [x] Assemble new folder and ZIP; verify inventory and hashes. Snapshot old dist archives/model files.
- [x] Launch extracted package while original services are stopped; isolated preflight with invalid PYTHONHOME/PYTHONPATH; verify local inference and CRM two periods, zero training requests.
- [x] Stop only package processes; relocate to a second directory and restart without setup. Restore original development services; verify 76 original archive/model files unchanged and 181 regression tests (180 passed, 1 training dependency skip).

**Acceptance finding:** Native JEV cannot open an absolute model path containing Chinese characters. The existing development launcher already avoids this with a relative ASCII path. Portable startup now uses the same approach (`../../model/model` from its JEV binary folder); a dedicated regression test reproduced the failure before the fix.

**Final evidence:** `docs/完整版免安装包验收记录.md` and `tmp/portable-full-20261203/`. Final archive has 29,279 manifest files, all CRC/SHA256 verified. Added exit polling and explicit CIM failure detection so stopping cannot silently lose ownership records. Same-host relocation/isolation verified; no fresh Windows-machine or physical network-disconnection claim.

