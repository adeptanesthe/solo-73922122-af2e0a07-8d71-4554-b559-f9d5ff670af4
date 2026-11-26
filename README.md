# Voxel MaxPool Occlusion-View API

FastAPI + NumPy service for the occlusion-view workflow in point-cloud
segmentation training. One uploaded frame derives many immutable **views**
(masking / restoring batches of points). Each edit returns a new view id and
the per-channel maxima of every non-empty voxel. Backward on *any* view routes
upstream voxel gradients to the point ids that were winning **at that view's
time**, with deterministic smallest-id tie-breaking.

To make ablation training fast on dense voxels, every frame keeps a resident
**sqrt-decomposition pool index** (`O(N*C)` cells): each voxel's id-ordered
members are split into buckets of `ceil(sqrt(M))` rows, so a single-point
visibility flip rebuilds exactly one bucket — `O(C*sqrt(M))` per flip instead
of a full `O(M*C)` voxel rescan.

## Implemented behavior (requirement map)

| Requirement | Implementation |
| --- | --- |
| Unique point ids, integer voxel coords, equal-length features | `POST /pointclouds`; strict validation (`DUPLICATE_POINT_ID`, `NON_INTEGER_COORD`, `FEATURE_DIM_MISMATCH`, …). Columnar and row-object JSON shapes accepted. |
| Initial view: all points visible | Root view `view_id` returned on upload; empty `vis_delta` means default-visible. |
| Batch mask / restore on **any** view → new view id + all non-empty voxel maxima | `POST /views/{view_id}/mask`, `/restore`, `/edit` (also frame-scoped `…/pointclouds/{fid}/views/{ref}/…`, body-level `/mask`, `/restore`, `/edit`). Response includes `view_id` and full `voxels` / `max_values` / `winner_point_ids`. |
| Ties → smallest point id per channel | Members of each voxel are stored ascending by point id; buckets keep the **first** visible argmax and voxel queries take the **first** achieving bucket, so exact ties resolve to the smallest id. Verified by randomized brute-force tests. |
| Per-flip winner update ≤ `O(C*sqrt(M))` | Per-frame `PoolIndex`: per-voxel buckets of `ceil(sqrt(M))` rows with per-bucket per-channel max/argmax. One flip → one bucket rebuild (`O(C*sqrt(M))`); voxel read-out scans `sqrt(M)` buckets. Measured: exactly `C*ceil(sqrt(M))` cell updates per flip (see below). |
| Same-branch chained edits: index cost ∝ batch flips, depth-independent | The index mirrors the last edited view; continuing from it needs **no** chain walking — base visibility is read from the index in `O(K)` and only the batch's `K` flips are applied. Measured: 1 flip / 1 bucket rebuild at depth 1 and depth 201 alike. |
| Per-frame resident index ≤ `O(N*C)`; views keep only deltas | Bucket count ≤ `N` (one voxel of `M` points gets `ceil(sqrt(M)) ≤ M` buckets), so `feat_flat`/`bucket_val`/`bucket_win` total ≤ `3*N*C` values plus `O(N)` row maps. Each view still stores only `vis_delta` (`K`) + dirty-voxel results (`D*C`). Exposed as `pool_index` in `GET /pointclouds/{fid}` and `delta` in every view response. |
| Interleaved two-branch edits start from the specified view's visible points | Switching branches re-syncs the index by diffing the two lineages' deltas (nearest-ancestor-wins) and applying only the flips that differ; correctness verified against brute force after every one of 80 randomized interleaved edits. |
| Unknown point id in an edit → reject whole request | All ids are resolved first; any unknown id yields `400 UNKNOWN_POINT_IDS` with the full list — no view allocated, **no index mutation**, no state change. Later edits see only valid requests' state. |
| Backward by view id → gradients routed by then-winners | `POST /views/{view_id}/backward` and `POST /backward`. Winners resolve from the immutable delta chain (never the mutable index), so old views keep their old routing. Returns `sparse_gradients`, COO `sparse`, `point_gradients`, `gradients_by_point`, and point-aligned `dense_gradients` for small clouds (auto-sparse at >65 536 cells; `?dense=true` to force). |
| Docker Compose start; `/docs` demo of two branches masking the same winner → different new winners | `docker compose up --build` → <http://localhost:8000/docs>. `POST /demo/walkthrough` runs the self-checking story including the interleaved two-branch scenario (branch A: mask winner `1` → new winner `2`; branch B: hide `2` first, then mask the same winner `1` → new winner `3`). |

### Delta-chain + pool-index design

```
Frame (immutable): ids, int coords, [N,C] features, voxel grouping,
                   per-voxel member indices sorted by point id
PoolIndex (per frame, resident, O(N*C) cells, mutable cache):
                   feat_flat [N,C]   features in (voxel, id) order
                   vis_flat  [N]     visibility of the *indexed* view
                   buckets           ceil(sqrt(M)) rows each, <= N buckets
                   bucket_val/win    [TB,C] per-bucket max + first argmax
                   view              the one view it currently mirrors
View root  (depth 0): results for ALL voxels (baseline resident state)
View child (depth k): parent pointer
                      vis_delta   {pidx: visible}   # K actual flips
                      dirty_vidx  [D]
                      values       [D,C] float64     # recomputed maxima
                      winner_pidx  [D,C] int64 (-1 = empty voxel)
                      index_stats  O(1) workload bookkeeping of the edit
```

* **Flip** = one bucket rebuild: `O(C*ceil(sqrt(M)))`.
* **Voxel read-out** = max over its `sqrt(M)` buckets: `O(C*sqrt(M))`.
* **Same-branch continue** = `K` flips, nothing else (depth-independent).
* **Branch switch** = lineage-diff flips only; views stay the source of truth,
  so old views and backward never depend on the index.

## Quick start

### Docker Compose

```bash
docker compose up --build
# then open:
#   http://localhost:8000/docs      (Swagger UI)
#   http://localhost:8000/health
```

Host port `8000` can be overridden with `APP_PORT=8080 docker compose up`.

Optional host-side HTTP demo (Python stdlib only):

```bash
python scripts/demo.py http://localhost:8000
# or inside the container:
docker compose exec voxel-pool-api python scripts/demo.py
```

### Local virtualenv (without Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
pytest -q
```

## Demonstrating in `/docs` (click-by-click)

All request bodies already contain working examples — choose an example in
each endpoint and press **Execute**.

1. **One-call self-check:** open `POST /demo/walkthrough` → **Execute**.
   It uploads the demo cloud, masks, restores, branches, runs **two
   interleaved branches that mask the same winner and get different new
   winners**, measures the dense-voxel index workload, performs backward on
   the old masked view, and checks atomic unknown-id rejection
   (`"all_checks_passed": true`).
2. **Upload:** `POST /pointclouds` → Execute. Note `frame_id` and
   `view_id` (the initial all-visible view, e.g. `1`). Voxel 0 winners are
   `[1, 2]` — channel 0 is a `10 == 10` tie between ids `1` and `2`, so the
   smallest id (`1`) wins.
3. **Mask:** `POST /views/{view_id}/mask` (use the returned id) with
   `{"point_ids":[1]}`. The response has a **new** `view_id`; voxel 0 winners
   become `[2, 2]`, `recomputed_voxels = 1`, and `index_update` shows
   `visibility_flips = 1`, `bucket_recomputes = 1`.
4. **Restore:** `POST /views/{view_id}/restore` using the masked view's id
   with `{"point_ids":[1]}` → another new id; winners return to `[1, 2]`.
5. **Two branches, same winner masked:** from the initial view, mask `[1]`
   (branch A → winners `[2,2]`); from the initial view mask `[2]`, then on
   that child mask `[1]` (branch B → winners `[3,3]`). Both branches masked
   the same winner point `1` but landed on **different new winners** (`2`
   vs `3`) because each edit starts from its own base view's visible points.
6. **Old-view backward:** call `POST /views/{branchA_view_id}/backward` with
   ```json
   {"grad_output": [
     {"voxel_index": 0, "grad": [1.0, 2.0]},
     {"voxel_index": 1, "grad": [3.0, 4.0]}
   ]}
   ```
   Even though newer branches changed voxel 0, the old masked view still
   routes both channels of voxel 0 to point `2`:
   `dense_gradients == [[0,0],[1,2],[0,0],[0,4],[3,0]]` (point order 1…5).

### Backward payload formats accepted

* `{"grad_output":[{"voxel_coord":[0,0,0],"grad":[…]}, …]}`
* same with `"voxel_index"` / `"voxel_id"`
* columnar `{"voxel_coords":[…], "grad_values":[…]}`
* positional `{"grad_values":[[…], …]}` aligned to the response's non-empty
  voxel order (or all `frame.num_voxels` frame voxels, empty ones skipped)
* body-level `POST /backward` with `"view_id"`
* mapping `{"gradients_by_voxel": {"0,0,0": […]}}`

Unknown / currently-empty voxel references are ignored by default and listed
under `parse`; pass `"strict": true` to reject them with 4xx.

## API surface

| Method & path | Purpose |
| --- | --- |
| `POST /pointclouds` (`/point_clouds`, `/frames`, `/upload`, `/api/v1/…`) | Upload frame + initial view |
| `GET /pointclouds`, `GET /pointclouds/{frame_id}` | List / frame detail with voxel membership + `pool_index` residency & workload |
| `GET /views`, `GET /views/{view_id}`, `GET /views/{view_id}/output` | View metadata + resolved forward output (incl. per-edit `index_update`) |
| `POST /views/{view_id}/mask` · `/restore` · `/edit` | Delta edits → new view + full output |
| `POST /pointclouds/{fid}/views/{initial|latest|id}/mask|restore` | Frame-scoped edits (`initial` alias) |
| `POST /mask` · `/restore` · `/edit` | Same, with `view_id` in the JSON body |
| `POST /views/{view_id}/backward` · `POST /backward` | Sparse / dense point gradients |
| `POST|GET /demo/walkthrough` | Self-checking scenario (incl. two-branch winner divergence + dense-voxel workload) |
| `GET /health` · `GET /stats` | Liveness and cumulative recompute / index-workload counters |

View references accept `3`, `"3"`, `"v3"`, `"view-3"`, `"view_003"`.

## Project layout

```
app/core.py      # Frame/View/Store engine, PoolIndex sqrt-decomposition, delta resolution
app/parsing.py   # tolerant request parsing (multiple JSON shapes)
app/responses.py # JSON serialization
app/demo.py      # deterministic self-checking walkthrough
app/main.py      # FastAPI routes + OpenAPI examples
scripts/demo.py  # stdlib-only HTTP demo for docker compose
tests/           # 22 engine + 22 HTTP tests
Dockerfile docker-compose.yml requirements*.txt
```

## Verification results

Executed in the delivery environment with Python 3.11 and the pinned
dependencies installed into an isolated prefix (no Docker daemon/CLI exists in
this build sandbox, so the image itself was not built here):

* `pytest -q` → **44 passed** (22 engine + 22 HTTP).
* Live `uvicorn` server (started with only `requirements.txt` importable,
  i.e. the image's runtime dependency set): `python scripts/demo.py` →
  **17/17 checks passed**; `POST /demo/walkthrough` → **24/24 checks**.
* Replayed **all 17 request examples embedded in `/docs`** over real HTTP →
  all `200`; `/docs`, `/openapi.json`, `/health`, `/stats` all `200`.
* Randomized differential test vs. a brute-force Python implementation
  (320 points incl. one 150-point dense voxel, 5 channels, tie-heavy integer
  features): **80 interleaved mask/restore edits across random branches, full
  per-voxel output compared after every edit**, plus backward on old views —
  all channel maxima / tie winners / routed gradients matched exactly.
* **Dense-voxel single-point edit workload** (measured via `index_update`
  counters and wall time, vs. the previous full-voxel recompute path):

  | M (points in voxel) | C | bucket rows scanned (⌈√M⌉ bound) | channel cell updates | full recompute cells | edit wall time | old path wall time |
  | --- | --- | --- | --- | --- | --- | --- |
  | 10 000 | 4 | 100 (100) | 400 | 40 000 | ~0.39 ms | ~26 ms |
  | 100 000 | 8 | 317 (317) | 2 536 | 800 000 | ~0.55 ms | ~292 ms |
  | 100 000 | 16 | 317 (317) | 5 072 | 1 600 000 | ~0.58 ms | ~421 ms |
  | 1 000 000 | 8 | 1 000 (1 000) | 8 000 | 8 000 000 | ~1.07 ms | ~3 796 ms |

  Every flip rebuilt **exactly one bucket** (`bucket_recomputes = 1`) and
  touched exactly `C*ceil(sqrt(M))` channel cells — the `O(C√M)` bound.
* **Depth independence:** 200 chained mask/restore edits on the same branch
  (final depth 201, M=100 000, C=8) cost `1 flip / 1 bucket rebuild / 0 sync
  flips` each, ~0.38 ms per edit at every depth.
* **Resident index size:** 100 000×16 frame → index ≈ 1.19 N*C cells
  (≤ the `3*N*C` bound; reported per frame as `pool_index.resident_cells`);
  a chain of edits does not grow it. Index build adds ~0.24 s one-shot to a
  1.75 s 100 000×16 frame upload.
* 200 concurrent branching edits via a 20-thread pool → all view ids unique.
* `docker-compose.yml` parses as valid YAML (service + healthcheck); the
  image `HEALTHCHECK` one-liner was executed successfully against a live
  server; `pip install -r requirements.txt` into a clean target succeeded and
  the app + walkthrough ran with exactly that runtime dependency set.

## Known limitations / unfinished items

* **Docker Compose was not actually launched here** — this sandbox has neither
  the `docker`/`docker-compose`/`podman` CLI nor a daemon socket, and no root
  to install one. The Compose file, Dockerfile and healthcheck are provided
  and statically/dependency verified (see above); `docker compose up --build`
  must be confirmed on a Docker-capable host.
* **Branch switching is not depth-free by design**: alternating edits between
  two branches re-syncs the index with `O(lineage-diff)` flips (each still
  `O(C√M)`). The guaranteed depth-independent bound applies to same-branch
  continuation, which is the ablation-training hot path; interleaved edits
  remain exactly correct (brute-force verified).
* Delta-chain resolution cost grows with lineage depth for full-output
  assembly; very long chains could be accelerated with periodic snapshots
  (per-edit index updates themselves stay `O(K*C√M)` regardless of depth).
* Storage is **in-process memory only**; there is no persistence,
  authentication or multi-tenancy (frame ids are sequential). Restarting the
  container loses state. This matches the interactive training-session scope.
* The full dense `N×C` backward matrix is omitted by default for large clouds;
  force it with `?dense=true` if your client wants point-aligned dense grads.
* Coordinates are integer lists (any dimension ≥ 1); dict-style `{x,y,z}`
  coordinates are not parsed.
