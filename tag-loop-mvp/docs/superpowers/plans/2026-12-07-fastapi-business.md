# Business FastAPI migration implementation plan

**Goal:** Move the business API to native FastAPI while retaining independent business/model processes and existing HTTP behavior.

**Architecture:** Existing domain functions and SQLite transactions remain in place. Sync business handlers use a per-request FastAPI dependency for parsed JSON/query/form/upload data. Native Starlette responses carry JSON, CSV and ZIP downloads, Uvicorn hosts the business app. No Flask or WSGI hosting in the runtime path.

**Tech stack:** Python 3.12, FastAPI, Starlette, Uvicorn, python-multipart, HTTPX/ASGI TestClient, existing Vue frontend.

**Approved scope:** User explicitly requested the migration, full regression and CRM import/review/export verification. Model process stays separate. No model training or changes to actual pilot/portable archives. Existing uncommitted improvements remain intact. Work uses the existing project checkout so established environments and model services remain available.

## Tasks

- [x] Add request-scoped parsing and bounded ASGI upload handling with targeted tests.
- [x] Convert native routes, response types, trial-mode guard and entry point to FastAPI/Uvicorn; preserve URLs, status codes, payloads, download lifecycle and startup recovery.
- [x] Update test harness and offline smoke tooling to exercise actual ASGI transport.
- [x] Update runtime/test dependencies, current source packaging lists and current documentation.
- [x] Run full backend/frontend regression and build; run real local CRM two-period browser flow with isolated SQLite data and model process.
- [x] Review changes and confirm protected database/model/archive files remain unchanged.

## Verification focus

Request state must not cross simultaneous JSON/multipart requests. Large bodies must return the established 413 response. CSV/XLSX import and Chinese downloads must preserve bytes and filenames. Trial-mode restrictions and duplicate review/idempotency behavior must remain intact. ZIP temporary files must be cleaned after response delivery. Real inference endpoints remain in the independent model service.

## Observed verification — 2026-12-07

- Backend: `python -B -m unittest discover -s tests`, 204 discovered, 203 passed, 1 skipped (real LoRA training needs the optional ML dependencies; training was not run).
- Frontend: `npm test`, 50 passed; `npm run build` succeeded. `pip check` reported no broken requirements.
- Real local browser acceptance used native Uvicorn business API, a separate BGE FastAPI process and separate JEV process, with a temporary SQLite database. CRM period 1: 4 confirmed/exported; period 2: 5 confirmed/exported, including 3 inherited results. Exported levels, categories and reviewers matched the saved records for all 9 rows.
- Checked draft preservation, separate training page, Excel preview/cancel, batch restoration after refresh, completed review background tasks, zero training POSTs and zero browser script errors.
- Independent review found two compatibility gaps (multipart error envelope and HEAD routes); both reproduced with failing tests, fixed, and passed the final regression and follow-up review.
- SHA-256 comparisons found no changes to the existing models, original business database/model file or existing ZIP archives; no new model files. Evidence is under ignored `tmp/fastapi-crm-acceptance/`, `tmp/fastapi-tests-final.txt` and `tmp/fastapi-protected-after.json`.
