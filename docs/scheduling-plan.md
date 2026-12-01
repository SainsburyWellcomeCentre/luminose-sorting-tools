# Plan: resource-aware scheduling

Status: **Phases 1, 2, 3 (except 3.4) and 5 implemented on 2026-12-01.**
Open: 3.4 (measure the write on Ceph from a SLURM job; needs the cluster)
and Phase 4 (deliberately not built; see development.md "Design history").
Local working file, not tracked in git: delete it once 3.4 is measured.

**Already done (2026-12-01, outside the phases below):**
- `min_free_vram_gib` default 10 → 8 (code, `config.example.yml`, test,
  docs). The user confirmed 8 and the other suggestions in this plan.
- `docs/benchmarks.md` added; README gained "How work is scheduled" (current
  behaviour), updated GPU requirements, "Parallel shanks" sizing, a
  re-sorting variability note; `AGENTS.md` and `development.md` gained
  performance facts and the re-measure rule.

## Goals

1. **Never trade quality for speed.** Kilosort4 parameters are never changed
   by the scheduler. Parallelism only changes *when* and *where* a sort runs,
   never *how*. An OOM is retried with identical settings or fails.
2. **Scale up on big GPUs.** A 24 / 48 / 72 / 80 GB card runs several shanks
   at once, as many as GPU memory, CPU and RAM allow.
3. **Degrade cleanly on small GPUs (6–8 GB).** One shank at a time, no
   alarming warnings when that is expected, a clear failure message if a
   shank does not fit at quality defaults.
4. **Keep GPUs busy.** No idle GPU while work is pending.
5. **Be explicit.** The README states exactly how work is queued.

## Benchmark results

Moved to [benchmarks.md](benchmarks.md) (kept in the repo). Key numbers:
peak 2.7–4.1 GiB GPU memory and up to 7.1 GiB RAM per sort; 4 sorts on one
GPU = 2.35× faster per session than 1 at a time (2 = 1.43× on the GPU
stages); a lone sort uses ~24 % of the GPU; `recording.dat` write = 14 min
of a 53 min lone sort, 6–9× faster with thread workers, byte-identical;
sharing the GPU does not change results beyond KS4's run-to-run variation.

### VRAM budget (decided: 8)

- **`vram_per_sort_gib: 8`** (≈ 2× the largest measured peak, 4.1 GiB). It
  covers longer sessions (largest here is 385 GB / 4.6 h, +27 %) and denser
  shanks. An OOM while sharing is retried serially at the same settings, so
  a budget that is too tight costs time, never quality.
- 12 (considered, rejected) is 3× the measured peak. It costs concurrency
  on mid-size cards: 24 GB → 1 sort instead of 2; 48 GB → 3 instead of 4+.
  On an HPC job with one GPU the budget only matters on cards ≥ 2× budget.
- **`min_gpu_gib: 5`**: below this a GPU gets no slot. 6–8 GB cards get one
  slot and sort one shank at a time. This data fits comfortably.
- Re-check against the Phase 1 measurements from other animals and from
  the longest session before freezing the defaults.

## Current behaviour (baseline)

- Sessions/animals run strictly in sequence (`main` loop). The only
  parallelism is across shanks of one session, with a barrier at the end of
  each session.
- Slots are fixed at startup: auto mode = at most **one slot per GPU**
  regardless of size. This workstation therefore sorts one shank at a time
  (3.5 h for the benchmark session instead of 1.5 h).
- If no GPU has `min_free_vram_gib` free, only the single best GPU is used,
  even with several small GPUs.
- No wait for a busy GPU before a sort, only in Layer 2 (end of run).
- `recording.dat` is written inside the sort child with `n_jobs=1`: 14 min
  per shank with the GPU slot reserved and idle (27 % of a solo sort).
- `n_jobs` defaults from `os.cpu_count()` (whole node on SLURM); each KS4
  child lets torch use every core.
- SIGTERM (SLURM time limit) skips the `finally` → `.sort.lock` is left; a
  resubmission on another node then silently skips the session.
- SLURM: one task per *session* (both probes in series), no array throttle.
- Bug: `attempts[].started` is taken *after* the sort finishes
  (`sort_shank`), so it is really the end time.

## Design decisions

| # | Decision | Why |
|---|---|---|
| D1 | GPU memory is **budgeted per sort**: `vram_per_sort_gib` (default **8**). Slots per GPU = `min(max_sorts_per_gpu, max(1, floor((startup_free − 1 GiB) / budget)))` for every GPU with ≥ `min_gpu_gib` (default 5) free. | Scales with card size; a small GPU still gets one slot; several small GPUs each get one. |
| D2 | `max_sorts_per_gpu` (default **4**): measured scaling holds to 4; not measured beyond. Raise only after measuring. | GPU compute is shared; returns diminish (1.43× at 2, 2.13× at 4). |
| D3 | Admission is **budget accounting**, not only a live free-memory check. A GPU accepts a sort if its remaining budget ≥ `vram_per_sort_gib`. If no sort of ours is running on it and live free < budget, **wait** (poll 15 s, timeout `gpu_wait_timeout_s`, default 1800) instead of launching into an OOM. | KS4's peak comes late (clustering), so a live check at launch can't see a sibling's future peak; the wait handles other users on shared machines. |
| D4 | Total slots are also capped by CPU (`cpus // 2`: one busy core per KS4 child plus write threads) and RAM (`available_ram // ram_per_sort_gib`, default **8**; measured peak 7.1). | Prevents overwhelming the host. |
| D5 | Each sort child gets `torch.set_num_threads(max(2, cpus // slots))`; CPU count from `os.sched_getaffinity(0)`. | No oversubscription; respects SLURM cgroups / `taskset`. |
| D6 | `min_free_vram_gib` becomes a deprecated alias of `vram_per_sort_gib` (notice, like the old `slurm:` key); `--min-free-vram` → `--vram-per-sort`. | No broken configs. |
| D7 | `max_parallel: N > 0` stays an exact user override (RAM cap still warns). | Expert escape hatch. |
| D8 | Every attempt records measured `peak_vram_gib`, `peak_rss_gib`, `dat_write_s`, `sort_s`; the end-of-run summary prints the max and suggests a `vram_per_sort_gib` (max × 2, rounded up). No automatic learning. | Budgets stay data-driven, transparent and reproducible. |
| D9 | `recording.dat` is written **before** the GPU slot is taken, in the parent, with thread workers (`pool_engine="thread"`, `n_jobs` from the CPU share). Output must be byte-identical (verified in benchmarks.md). | Frees the GPU slot for 14 min per shank; ~6–9× faster write on NVMe. |
| D10 | OOM rules (Layer 1 / Layer 2) unchanged in meaning; "shared GPU" still means another of our sorts overlapped on that GPU. | Already tested and quality-safe. |

## Phase 1: correctness and measurement

1. **SIGTERM → clean exit.** In `main`, install a handler that raises
   `SystemExit(143)`; terminate sort children in `_run_sorter_isolated`
   (`proc.terminate()` on exception) so the `finally` in `run_session`
   removes the lock.
2. **SLURM-aware stale lock.** In `acquire_session_lock`, a lock from
   another host with a `slurm_job_id` is stale if `squeue -h -j <id>`
   returns nothing (and `squeue` exists). Otherwise keep current behaviour.
3. **CPU count.** Helper `pc.available_cpus()` = `len(os.sched_getaffinity(0))`;
   use it for the `n_jobs` default and in `00_check_environment.py`.
4. **Per-child thread cap.** Pass `n_threads` into `_sort_subprocess_target`;
   call `torch.set_num_threads(n_threads)` before `run_sorter`.
5. **Measurements in the child**, added to the queue result and the attempt:
   - `peak_vram_gib`: `torch.cuda.max_memory_reserved()` + CUDA context
     overhead (free before vs after `torch.cuda.init()`). Cross-check once
     against nvidia-smi (expect ≈ 2.9–4.1 GiB on the benchmark session).
   - `peak_rss_gib`: `resource.getrusage(RUSAGE_SELF).ru_maxrss`.
   - `dat_write_s` and `sort_s` (time `write_binary_recording` separately
     once D9 lands; until then parse KS4's "Preprocessing filters computed"
     timestamp).
6. Fix `attempts[].started` (take the timestamp before the sort).
7. Query GPUs in the parent without keeping a CUDA context (e.g.
   `torch.cuda.mem_get_info` in a short-lived spawn child, or `nvidia-smi
   --query-gpu`), saving 334 MiB per GPU for the whole run. Low priority.
8. End-of-run summary: max peak VRAM/RSS + suggested `vram_per_sort_gib`.
9. Tests: lock staleness with mocked `squeue`; SIGTERM handler removes the
   lock (subprocess test); attempt dict contains the new fields (fake
   child); `started` precedes the end.

## Phase 2: memory-aware slots and write outside the slot (the big wins)

### 2a. Slots

1. Replace `select_gpu_slots` with a pure planner in `pipeline_config.py`:
   `plan_capacity(devices, cpus, ram_gib, cfg) -> CapacityPlan`
   (per-GPU slot counts, total cap, binding constraint, human note).
   Expected with defaults (budget 8, max 4 per GPU, min 5; the
   config key today is `min_free_vram_gib`, already 8):
   72 GB → 4; 48 GB → 4; 24 GB → 2; 16 GB → 1; 10 GB → 1; 8 GB → 1 (quiet
   note); 6 GB → 1; 2 × 8 GB → 2; 4 GB → 0 → clear error naming the GPU.
   Then capped by CPU (D4) and RAM (D4).
2. Replace `GpuSlotPool` with `GpuBudgetPool` (D3): `acquire()` picks the
   GPU with the most remaining budget; waits on a condition variable; the
   idle-GPU live-free wait reuses `wait_for_vram`.
3. Config: `vram_per_sort_gib`, `max_sorts_per_gpu`, `min_gpu_gib`,
   `ram_per_sort_gib`, `gpu_wait_timeout_s` (all optional, documented);
   alias handling for `min_free_vram_gib` (D6). Update
   `config.example.yml`.
4. Small-GPU path: the startup panel says "1 shank at a time on GPU 0
   (8 GB)". Warn only when free < budget, and say that an OOM fails rather
   than lowering settings.
5. Tests: planner table above (pure function, no GPU); budget pool
   concurrency (threads, fake GPUs); alias notice.

### 2b. `recording.dat` outside the GPU slot (D9)

1. In the shank worker, before `gpu_pool.acquire()`: write the cleaned
   shank recording to `shank<N>/kilosort4_staging/recording.dat` with
   `write_binary_recording(..., n_jobs=k, pool_engine="thread")`, where `k`
   = CPU share for this worker. Load it back as a binary recording (keeps
   probe/channel metadata: use `rec.save(format="binary", folder=...)` or
   attach the probe again) and pass that to `_run_sorter_isolated`. KS4
   then uses it directly and does not rewrite.
2. After a successful sort: move the file into `sorter_output/` and run
   `make_dat_path_relative` (already rewrites `dat_path`). With
   `keep_recording_dat: false`, delete the staged file. On failure/OOM
   keep it for the retry (Layer 1/2 skip the write), delete it at the end.
3. `spikeinterface_recording.json` must still describe the raw-based
   recording (for `load_shank` without the dat): save the provenance from
   the pre-write recording, not the binary one. Check `curation.load_shank`.
4. Write-ahead: allow up to `slots` writes in flight plus 1 ahead, so on a
   1-slot GPU the next shank's write overlaps the current sort (hides the
   14 min write: ≈ 53 → 40 min per shank on a small GPU).
5. Disk preflight: count staged files in the concurrent peak when
   `keep_recording_dat: false`.
6. Quality gate (test on real data once): staged `recording.dat` is
   byte-identical to the one the KS4 wrapper writes with `n_jobs=1`.
7. `kilosort4.n_jobs` stays forced to 1 (the wrapper no longer writes).

### 2c. Real check on this workstation

Smallest session again, auto mode. Expect 4 concurrent sorts, write
≈ 2–4 min per shank, session ≈ 1.2 h (from 1.5 h at `max_parallel 4`
today, 3.5 h in auto today). Compare unit counts and agreement with
benchmarks.md, and add the new run to it.

## Phase 3: SLURM

1. **One task per stream:** `--list-tasks` prints
   `<animal>/<session>/<stream>`; `run_kilosort_array.sbatch` passes
   `--stream`; add `--stream NAME` to the CLI. The per-stream lock already
   matches. Update `tests/test_submit.py`.
2. **`submit.sh --max-concurrent K`** → `--array=0-$((N-1))%K`; default
   unset, documented.
3. With Phase 2, `--gres gpu:<≥16 GB>:1` runs 2+ shanks in parallel. Defaults
   to revisit: `--mem 64G` fits 4 sorts (4 × 8 GiB + parent); `--cpus-per-task
   8` gives 4 sorts 2 cores each. Document: GPUs ≥ 8 GB all work for this data;
   ≥ 24 GB → 2 at once; ≥ 40 GB → 4 at once.
4. Measure the write on Ceph once (one job, `dat_write_s`); if it is
   read-bound, consider writing all shanks of a probe in one pass over the
   raw file (one read, 4 outputs) as a follow-up.

## Phase 4: global shank queue (only if Phase 2 numbers justify it)

Bad-channel detection takes only ~30 s per session, so CPU-prep lookahead is
not worth it. The remaining value is:
- more than 4 sorts at once on big GPUs (sessions have 4 shanks; the GPU
  was only 53 % busy at 4), if a test shows gains above 4;
- no idle tail at the end of each session (and on resumes with 1–3 shanks
  left).

Design if pursued: GPU workers pull `(session, shank)` tasks from one queue
(largest first, raw bytes × good channels); a per-session tracker writes the
report and releases the lock after the session's last shank; Layer 1 becomes
"retry once no other sort of ours runs on that GPU"; the session lock is
taken at prep. Tests: one report per session, locks always released,
ordering, Layer 1 trigger.

## Phase 5: docs (update alongside each phase, finalise here)

- README "How work is scheduled" exists and describes today's behaviour:
  rewrite it for the new behaviour (budget slots, slot table from 2a,
  waiting, write stage, `--max-concurrent`). Drop the "set
  `max_parallel` to free ÷ 8" advice there and in "Parallel shanks" once
  auto mode does it.
- Rename `min_free_vram_gib` → `vram_per_sort_gib` everywhere (README
  Requirements, Troubleshooting, Run-config keys, `config.example.yml`,
  AGENTS.md invariant 4, development.md invariant 4).
- Update benchmarks.md "What this means for settings" and re-measure
  after Phase 2 (2c).
- Run-config key table, CLI table, `architecture.md` (GPU slots, OOM
  retries, session lock, write stage, flow), `development.md` invariants
  ("the scheduler never changes KS4 params").

## Verification checklist (each phase)

- `pytest` passes; new tests added as listed.
- `00_check_environment.py` and `--dry-run` work on this workstation.
- One real session sorted; unit counts and agreement compared with
  benchmarks.md; effective KS4 params in
  `preprocessing_report.json` unchanged.
- Git is left to the user (no commits by the agent).

## Reproducing the benchmark

See benchmarks.md, "Re-measuring". Phase 1's per-attempt measurements
replace the external `nvidia-smi` sampler.
