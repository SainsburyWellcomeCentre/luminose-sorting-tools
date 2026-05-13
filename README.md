# LUMS0013 — Neuropixels Spike Sorting Pipeline

Spike sorting for Neuropixels 2.0 (4-shank, NP2013) recordings from the
LUMS0013 luminose high-frequency go/no-go dataset, acquired with Open Ephys
Binary format and sorted using **Kilosort4** via **SpikeInterface**.

---

## Table of contents

1. [Hardware & software](#hardware--software)
2. [First-time setup](#first-time-setup)
3. [Quick start](#quick-start)
4. [Data layout](#data-layout)
5. [Scripts](#scripts)
6. [Preprocessing rationale](#preprocessing-rationale)
7. [Kilosort4 parameters](#kilosort4-parameters)
8. [Output files](#output-files)
9. [Typical run times](#typical-run-times)
10. [Troubleshooting](#troubleshooting)

---

## Hardware & software

| Component | Detail |
|---|---|
| Probe | NP2013 — Neuropixels 2.0 multishank, 4 shanks × 96 ch = 384 ch |
| Sample rate | 30 kHz |
| Acquisition | Open Ephys Binary (`.oebin` / `.dat`) — works with both Open Ephys PXIe and IMEC OneBox acquisition hardware as long as recording is via the Open Ephys GUI |
| GPU(s) | NVIDIA GPU; **≥16 GiB VRAM recommended** for local use. Auto-scales to multi-GPU. |
| Reference dev box | NVIDIA GeForce RTX 3080 (10 GiB VRAM) ⚠️ — *barely enough; large recordings may produce sorting failures on some shanks even after deferred retry. For a comfortable single-GPU local rig, choose a card with ≥16 GiB VRAM.* |
| Conda env | `spikesort` |
| SpikeInterface | 0.104.3 |
| Kilosort4 | 4.1.7 |
| PyTorch / CUDA | 2.11.0 / 13.0 |

### How the script scales across GPUs

- **Auto-detection.** At startup the script enumerates all visible CUDA
  devices.  Each shank's Kilosort4 sort runs in a freshly `spawn`-ed
  subprocess pinned to one GPU via `CUDA_VISIBLE_DEVICES`, so the child sees
  only that physical device as its `cuda:0`.
- **Auto parallelism is VRAM-aware.** The pool size is decided by total VRAM
  summed across visible CUDA devices:
  - **Total VRAM ≥ 16 GiB** → one slot per detected GPU.  Within a session,
    shanks are dispatched to a thread-safe `GpuSlotPool` so multiple shanks
    can sort concurrently when multiple GPUs are present (e.g. 4 shanks
    parallel on a 4-GPU workstation).
  - **Total VRAM < 16 GiB** → a single slot, pinned to the GPU with the most
    free VRAM.  All 4 shanks of a session sort fully serially.  This covers
    a single 10 GiB card (e.g. RTX 3080) as well as multi-small-GPU rigs
    like 2× 8 GiB, where each individual sort still wouldn't fit alongside
    a sibling.  The 16 GiB threshold lives in `01_run_kilosort4.py` as
    `SMALL_GPU_TOTAL_VRAM_GIB`.
- **Big single-GPU cards.** A 24 GiB / 48 GiB / 80 GiB GPU can comfortably fit
  multiple concurrent shanks.  Pass `--max-parallel N` to oversubscribe a
  single GPU (slots are round-robined across whatever GPUs are present);
  this user override bypasses the small-GPU policy.  Each Kilosort4 sort
  needs ~7–8 GiB peak; budget ~10 GiB headroom per slot.
- **Quality is never reduced — pre-emptively or reactively, on any GPU size.**
  Every attempt uses Kilosort4's recommended quality defaults
  (`cluster_downsampling=20`, `max_cluster_subset=25000`) — even on a 10 GiB
  card, and even after a CUDA OOM.  When a shank OOMs, it is **deferred**
  for retry once VRAM is free (within-session serial retry, then a final
  cross-session retry); see the **Clustering OOM** section in
  Troubleshooting for the full two-layer mechanism.

> **One instance per GPU set.** Running two copies of the script
> simultaneously on the same GPU(s) splits VRAM and causes CUDA OOM during
> clustering.  The script writes a per-session `.sort.lock` file and will
> refuse to start a duplicate sort.  If you have several GPUs, you can split
> them between two parallel script instances by setting
> `CUDA_VISIBLE_DEVICES` differently per instance.

---

## First-time setup

### 1. Create the `spikesort` conda env

The same recipe works on a local workstation and on the SWC HPC — all
runtime dependencies live in `pyproject.toml` and the conda env in
`environment.yml` is a thin wrapper that pip-installs the project into a
Python 3.11 conda-forge env:

```bash
mamba env create -f environment.yml
conda activate spikesort
```

(Substitute `conda env create` if you don't have mamba; mamba is much
faster.)  After dependency edits, refresh with:

```bash
mamba env update -f environment.yml --prune
```

If you'd rather install into an existing env, `pip install -e .` against
any Python 3.10–3.12 interpreter pulls the same dependencies.  See
[`how_to_run_in_slurm.md`](how_to_run_in_slurm.md) for the cluster
walkthrough.

### 2. Copy the example config and point it at your data

```bash
cp config.example.yml config.yml
$EDITOR config.yml          # set animals, raw_data_path, output_path, slurm
```

For SWC HPC, a tracked `config.cluster.yml` already lives in the repo root
with `slurm: true` and `/ceph` paths — edit it in place; you don't need to
copy from the example.  See [`how_to_run_in_slurm.md`](how_to_run_in_slurm.md)
for the full cluster walkthrough.

### 3. Run the environment check

```bash
conda run -n spikesort python 00_check_environment.py -f config.yml
```

This validates GPU/CUDA availability, SpikeInterface and Kilosort4 versions,
the per-animal data paths, and discovers all sortable sessions.  Fix any red
items before proceeding — the script exits with code 1 if a required
component is missing.

---

## Configuration

Both entry points (`00_check_environment.py` and `01_run_kilosort4.py`) read
the same YAML/JSON config, supplied via `-f`/`--file`:

```yaml
# config.yml
animals:
  - LUMS0013
  # - LUMS0014                # add more animals here as needed

raw_data_path: /mnt/ssd2tb/{animal}/luminose_hf_NPX
output_path:   /mnt/ssd2tb/{animal}/luminose_hf_kilosort

slurm: false                  # true on the SWC HPC cluster
max_parallel: 0               # 0 = auto VRAM-aware, N > 0 = override

# Optional — restrict which sessions get sorted.  Each entry is either a
# date (YYYY-MM-DD, matches any session recorded that day) or a full
# session folder name (exact match).  Empty / omitted = sort everything.
sessions:
  - 2026-04-29
  - LUMS0013_luminose_hf_goNogo_2026-04-30_12-23-43
```

| Field | Purpose |
|---|---|
| `animals` | List of animal IDs to process.  Each is sorted in turn. |
| `raw_data_path` | Path template for raw Open Ephys data.  `{animal}` is substituted per-animal at runtime. |
| `output_path` | Path template for Kilosort4 outputs.  `{animal}` is substituted per-animal. |
| `slurm` | `true` on the SWC HPC; `false` on a local workstation.  Affects only the end-of-run failure panel — local users get suggestions to retry on a bigger GPU or move to the cluster; cluster users get suggestions to request a larger-VRAM partition. |
| `max_parallel` | Default concurrency.  Overridden by the `--max-parallel` CLI flag if given. |
| `sessions` | Optional list of session filters.  Each entry is either a date (`YYYY-MM-DD`, substring match — picks every session recorded that day) or a full session folder name (exact match).  Empty / omitted = sort every discovered session.  Rules combine with OR.  The CLI flag `--session NAME` overrides this list. |

`{animal}` is optional in the path templates.  If it isn't present, the
template is shared across animals and discovery filters session folders by
`<animal>_*` prefix to avoid re-running the same sessions for each animal.

YAML and JSON are both accepted (auto-detected by file extension).  YAML
requires PyYAML (`pip install pyyaml`); the JSON form is stdlib-only.

### Selecting which sessions to sort

Three ways to narrow down the sort, in increasing order of "stickiness":

1. **`--session SESSION_NAME` (one-shot, CLI).** Exact folder-name match,
   single session.  Overrides any `sessions:` filter in the config.  Best
   for ad-hoc re-runs and for the SLURM array workflow, where each task
   targets one session.
2. **`sessions:` in the config (persistent, multi-session).** A list of
   rules; each rule is either a date (`YYYY-MM-DD`) or a full session
   name.  A session is included if it matches *any* rule.  Use this when
   you want to re-run "all of Monday's recordings" or a hand-picked
   subset and not have to remember the flag on every invocation.
3. **No filter (default).** All discovered sessions for every animal in
   `animals` are sorted.

Example — sort everything recorded on 28 April and one explicitly-named
session from 30 April:

```yaml
sessions:
  - 2026-04-28
  - LUMS0013_luminose_hf_goNogo_2026-04-30_12-23-43
```

Confirm the filter resolves to the sessions you expect before launching:

```bash
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --list-tasks
```

---

## Quick start

```bash
# 1. Validate preprocessing without running Kilosort4 (~1 min per session)
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --dry-run

# 2. Sort all sessions (run inside tmux — takes 3–6 h total)
tmux new -s sorting
conda run -n spikesort python 01_run_kilosort4.py -f config.yml
# Ctrl+B then D to detach; tmux attach -t sorting to re-attach
```

The dry run loads the data, applies preprocessing, and reports bad-channel
counts per shank — all in about a minute.  Check the numbers look reasonable
(2–15% bad channels per shank) before committing to the full sort.

---

## Data layout

```
/mnt/ssd2tb/LUMS0013/
  luminose_hf_NPX/                        ← raw recordings (input, read-only)
    LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31/
      Record Node 103/
        experiment1/recording1/
          continuous/
            Neuropix-PXI-110.ProbeA/       ← 384-ch probe data
              continuous.dat               ← int16 binary, [samples × channels]
            NI-DAQmx-102.PXIe-6341/        ← analog / TTL (ignored by sorting)
          structure.oebin                  ← metadata (channels, sample rate)
    LUMS0013_luminose_hf_goNogo_2026-04-29_10-59-38/
    LUMS0013_luminose_hf_goNogo_2026-04-30_12-23-43/   ← probe on PXI-112 slot

  luminose_hf_kilosort/                   ← sorting outputs (written by scripts)
    {session}/
      {stream_folder}/                    ← e.g. Neuropix-PXI-110.ProbeA
        shank{0..3}/
          bad_channels.json               ← bad channels detected for this shank
          kilosort4/
            sorter_output/                ← Phy-compatible Kilosort4 output
              spike_times.npy
              spike_clusters.npy
              params.py                   ← open this in Phy
              …
          .sort.lock                      ← present only while sorting is active
        preprocessing_report.json         ← session-level summary
    logs/
      run_kilosort4_{timestamp}.log
```

> **Note:** Session 3 (2026-04-30) uses `Neuropix-PXI-112.ProbeA` because the
> probe was plugged into a different PXI chassis slot that day.  The scripts
> discover the correct stream name automatically.

---

## Scripts

### `00_check_environment.py` — environment check

Verifies GPU, CUDA, SpikeInterface, Kilosort4, per-animal data paths, and
session discovery.  Run this first after any package change or when
troubleshooting.

```bash
conda run -n spikesort python 00_check_environment.py -f config.yml
```

---

### `01_run_kilosort4.py` — main sorting pipeline

```bash
# Dry-run: validate preprocessing only (no sorting launched)
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --dry-run

# Full sort — every animal × every session × 4 shanks
conda run -n spikesort python 01_run_kilosort4.py -f config.yml

# Sort one specific animal only (must appear in config.animals)
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --animal LUMS0013

# Sort one specific session only
conda run -n spikesort python 01_run_kilosort4.py -f config.yml \
    --session LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31

# Re-sort shanks that already have completed output (e.g. after tuning KS4_PARAMS)
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --overwrite

# Force a specific concurrency (e.g. on a 24+ GiB single GPU, run 2 shanks at once)
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --max-parallel 2

# List all (animal, session) tasks the config would run, one per line — used by SLURM
conda run -n spikesort python 01_run_kilosort4.py -f config.yml --list-tasks
```

**Flags:**

| Flag | Effect |
|---|---|
| `-f, --file, --config PATH` | **Required.** Path to YAML/JSON config (animals, paths, slurm flag). |
| `--dry-run` | Load data, apply preprocessing, detect bad channels, then stop.  No Kilosort4 launched. |
| `--animal ID` | Sort only this animal (must appear in `config.animals`).  Default: every animal in the config. |
| `--session NAME` | Process only this session folder (exact name).  Overrides `config.sessions` when both are set.  For multi-session or date-based filters, use the `sessions:` list in the config — see [Selecting which sessions to sort](#selecting-which-sessions-to-sort). |
| `--overwrite` | Re-sort shanks that already have a completed `kilosort4/` output folder.  Without this flag, already-sorted shanks are skipped. |
| `--max-parallel N` | Override `config.max_parallel`.  Default keeps the config value: `0` = auto (one slot per detected GPU when total VRAM ≥ 16 GiB, otherwise a single slot, fully serial).  Use `1` to force serial explicitly.  Set higher than `#GPUs` to oversubscribe a big-VRAM card; slots are round-robined across whatever GPUs are present.  Any `N > 0` bypasses the small-GPU safety policy. |
| `--list-tasks` | Print one `<animal>/<session>` pair per line on stdout, then exit.  Used by `slurm/run_kilosort_array.sbatch` to enumerate array tasks. |

**Normal behaviour without `--overwrite`:** shanks whose `kilosort4/sorter_output/spike_times.npy`
exists are printed as `SKIPPED` and left untouched.  Shanks that previously
failed or were interrupted (incomplete output) are automatically re-attempted —
no flag needed.

---

## Preprocessing rationale

Raw NP2.0 data requires two preprocessing steps before Kilosort4:

### 1. Phase shift correction (`phase_shift`)

Neuropixels 2.0 uses **time-division multiplexing (TDM)**: the ADC does not
sample all 384 channels simultaneously.  Each channel is sampled with a small
offset (fractions of a sample period relative to channel 0).  Without
correction, a spike waveform appears to propagate along the probe
("smearing"), which degrades template matching and inflates spike amplitudes
on neighbouring channels.

`sp.phase_shift(recording)` corrects these offsets in the frequency domain,
aligning all channels to the same virtual sampling instant.

### 2. Bad channel detection — applied **per shank**, not per probe

The `coherence+psd` method checks whether nearby channels share similar
low-frequency LFP signals.  A channel is flagged if it is incoherent with its
neighbours (dead / disconnected) or has anomalous power spectral density
(saturated / high-impedance noise).

**Why per shank:** channels from different shanks are physically separated and
will always be LFP-incoherent with each other — even if perfectly healthy.
Running detection across all 384 channels simultaneously causes the algorithm
to flag ~93% of channels as bad (false positives).  Splitting into 4 × 96-ch
single-shank recordings first produces realistic 2–15% bad-channel rates.

Labels assigned by the detector:

| Label | Meaning |
|---|---|
| `good` | No issue detected |
| `dead` | Flat signal — disconnected or broken electrode |
| `noise` | Anomalously high-amplitude noise |
| `out` | Outside tissue (above brain surface) |

Bad channels are removed from the recording before it is passed to Kilosort4.
The list is saved in `shank{n}/bad_channels.json` for reference.

### What Kilosort4 does internally (do NOT pre-apply)

| Step | KS4 parameter |
|---|---|
| High-pass filter (>300 Hz) | `highpass_cutoff=300` |
| Common average reference | `do_CAR=True` |
| Whitening | always applied |
| Non-rigid drift correction | `nblocks=5` — 5 independent depth blocks |

Applying these before Kilosort4 would double-filter the data and corrupt the
internal drift model.

---

## Kilosort4 parameters

Configured in `KS4_PARAMS` at the top of `01_run_kilosort4.py`:

| Parameter | Value | Notes |
|---|---|---|
| `torch_device` | `cuda` | Forces GPU; change to `auto` to fall back to CPU |
| `nblocks` | `5` | Non-rigid drift correction, 5 depth segments per shank.  Use `1` (rigid) for short (<30 min) recordings. |
| `do_CAR` | `True` | CAR computed within each 96-ch shank (coherent reference) |
| `Th_universal` | `9` | Detection threshold for universal templates |
| `Th_learned` | `8` | Detection threshold for data-driven templates |
| `batch_size` | `60000` | 2 s per GPU batch at 30 kHz (preprocessing/spike-detection).  Has no effect on the clustering-phase OOM seen on this GPU. |
| `clear_cache` | `True` | Flushes the GPU cache between batches to limit fragmentation |
| `save_extra_vars` | `False` | Skip the optional debug arrays in the sorter output |
| `use_binary_file` | `True` | Write KS4's preprocessed binary to disk (so subprocess restarts can resume cleanly) |
| `skip_kilosort_preprocessing` | `False` | Let KS4 do its internal HP filter / CAR / whitening / drift correction (we apply only `phase_shift` + bad-channel removal upstream) |
| `delete_recording_dat` | `True` | Removes the ~75 GB/shank temp binary after sorting |

**Clustering quality is never reduced — pre-emptively or reactively.**
`cluster_downsampling` and `max_cluster_subset` are intentionally **not**
set in `KS4_PARAMS`, so Kilosort4's recommended defaults
(`cluster_downsampling=20`, `max_cluster_subset=25000`) apply on every
attempt — first run, within-session retry, and cross-session retry alike.
When a shank OOMs, the pipeline reschedules it to run later with full
per-GPU VRAM rather than degrading clustering parameters; see the
troubleshooting section below for the deferred-retry mechanics.

---

## Output files

### `shank{n}/bad_channels.json`
```json
{
  "n_total": 96,
  "n_bad": 6,
  "method": "coherence+psd",
  "channels": {
    "CH1":  "dead",
    "CH10": "dead",
    "CH21": "noise"
  }
}
```

### `preprocessing_report.json`
Session-level summary: recording metadata, preprocessing steps applied, KS4
parameters, and per-shank channel and unit counts.

### `shank{n}/kilosort4/sorter_output/`
Standard Kilosort4 / Phy output: `spike_times.npy`, `spike_clusters.npy`,
`templates.npy`, `cluster_group.tsv`, etc.  Open in
[Phy](https://github.com/cortex-lab/phy) for manual curation:

```bash
conda run -n spikesort phy template-gui \
    /mnt/ssd2tb/LUMS0013/luminose_hf_kilosort/{session}/{stream}/shank0/kilosort4/sorter_output/params.py
```

---

## Typical run times (~4 h recordings, 4 shanks/session)

| Step | Time |
|---|---|
| Phase shift (lazy, no I/O) | < 1 s |
| Bad channel detection × 4 shanks | ~2 min / session |
| Kilosort4 per shank (~90 ch, 4 h recording) | ~1–4 h |

Scaling with GPU count (one shank per GPU by default):

| GPUs available | Session wall-time | All 3 sessions |
|---|---|---|
| 1 (e.g. RTX 3080 10 GiB) | ~5–16 h (shanks serial) | ~15–50 h |
| 2 | ~3–8 h (2 shanks parallel) | ~9–25 h |
| 4 (e.g. workstation) | ~1–4 h (all 4 shanks parallel) | ~3–12 h |

Big single-GPU cards (≥24 GiB) can additionally use `--max-parallel 2` (or
higher) to oversubscribe one GPU; budget ~10 GiB headroom per concurrent
shank.

---

## Troubleshooting

### `CUDA out of memory` during clustering / `FAIL Shank N`

There are two distinct OOM modes; the script handles both.  On GPUs with
≥16 GiB VRAM neither mode normally triggers.

**1. Two script instances on the same GPU set.** Each sort uses ~7–8 GiB
peak; two concurrent sorts on a 10 GiB card exceed VRAM during clustering.
The script writes a `.sort.lock` per session and refuses to start a duplicate.
Check for duplicates:

```bash
ps aux | grep 01_run_kilosort4
```

Kill the duplicate and re-run with `--overwrite`:

```bash
kill <duplicate-pid>
conda run -n spikesort python 01_run_kilosort4.py --overwrite
```

If you have multiple GPUs and want to run two pipeline instances in parallel,
split the GPUs between them with `CUDA_VISIBLE_DEVICES`, e.g.
`CUDA_VISIBLE_DEVICES=0,1 python 01_run_kilosort4.py --session A` and
`CUDA_VISIBLE_DEVICES=2,3 python 01_run_kilosort4.py --session B`.

**2. Clustering OOM on a single 10 GiB card.** Long recordings with many
detected spikes (~5M+ per shank) can exhaust VRAM inside Kilosort4's
clustering phase (`kmeans_plusplus` / `assign_iclust`).  The pipeline
**never reduces clustering quality** to fit a small card — quality
defaults stay constant across every attempt.  Three design choices keep
shanks sorting at quality defaults:

- **Per-shank subprocess isolation.** Each shank's sort runs in a freshly
  `spawn`-ed Python subprocess pinned to one GPU via `CUDA_VISIBLE_DEVICES`.
  When the subprocess exits, its CUDA context (and any fragmentation) is
  fully reclaimed, so the next shank on that GPU starts with the maximum
  possible VRAM.  This eliminates the "later shanks OOM more than earlier
  shanks" pattern caused by fragmentation accumulation within one process.
- **VRAM-aware auto parallelism.** When total VRAM across all visible GPUs
  is below `SMALL_GPU_TOTAL_VRAM_GIB` (16 GiB), the auto policy collapses
  the slot pool to a single slot pinned to the GPU with the most free
  VRAM, so shanks sort fully serially and each gets the maximum per-GPU
  VRAM available.  Above the threshold, one slot per detected GPU is
  used (parallel across GPUs).  `--max-parallel N` (any N > 0) overrides
  this safety policy.
- **Two-layer deferred OOM retry — all at quality defaults.**
  - **Layer 1 — within-session serial retry.** A shank that OOMs in the
    parallel pass is marked `oom_deferred`.  After the session's parallel
    pass joins (so all other shanks have released their VRAM), a serial
    retry runs on a pool slot with full per-GPU VRAM available, using the
    *same* `KS4_PARAMS` — no quality reduction.
  - **Layer 2 — cross-session retry.** If Layer 1 still OOMs, the shank
    stays `oom_deferred`.  After every other shank in the entire run
    has finished, `cross_session_oom_retry()` picks the GPU with the
    most free memory and waits for free VRAM to come back within
    `CROSS_SESSION_VRAM_TOLERANCE_GIB` of that GPU's *startup baseline*
    (free VRAM captured before any sort began — a percentage-of-total
    target would be unrealistic on workstations whose desktop / browser
    holds ~0.5 GiB of foreign VRAM).  The wait timeout is
    `CROSS_SESSION_VRAM_WAIT_S = 1800 s` (30 min), giving the user time
    to free the GPU manually if needed.  When VRAM is ready, the shank
    is retried one last time at the same quality defaults.
  - Only OOMs that persist through both layers appear as `FAILED` in the
    final summary, with a message asking the user to re-run with more
    VRAM available or on a bigger GPU.  The script never exits early due
    to a CUDA OOM.

If a shank still OOMs after both layers on a small card, the GPU genuinely
cannot fit it at quality defaults — move that shank to a larger-VRAM
machine (or, on the SWC HPC, request a larger-VRAM partition; see
`how_to_run_in_slurm.md`).  Clustering quality is not negotiable in this
pipeline; reducing landmark counts to force a fit is not an option.

---

### `FAIL Shank N → Folder ... kilosort4_output already exists`

SpikeInterface found a leftover output folder from a previous incomplete or
aborted run and refused to overwrite it.  The script handles this
automatically — incomplete output is cleared before each new attempt — so
this error should not appear in normal use.

If you do see it, a stale folder from an earlier test or manual run is sitting
in your working directory.  Delete it and re-run:

```bash
rm -rf /path/to/kilosort4_output   # path shown in the error message
conda run -n spikesort python 01_run_kilosort4.py
```

---

### `SKIP Shank N — output exists`

The shank was sorted in a previous run.  This is normal; the script skips
completed shanks by default.  To re-sort them (e.g. after changing
`KS4_PARAMS`), add `--overwrite`:

```bash
conda run -n spikesort python 01_run_kilosort4.py --overwrite
```

---

### `CUDA not available — aborting`

The script requires an NVIDIA GPU.  Run the environment check to diagnose:

```bash
conda run -n spikesort python 00_check_environment.py
```

Common causes: wrong conda environment activated, PyTorch installed without
CUDA support, or the GPU driver needs a restart.

---

### `No Neuropixels sessions found`

The raw data path (`/mnt/ssd2tb/LUMS0013/luminose_hf_NPX`) is not mounted or
is empty.  Check that the SSD is mounted and the session folders are present.

---

### `Could not load the Qt platform plugin "xcb"` / core dumped

Kilosort4 generates drift-correction plots via matplotlib, which on a headless
server tries to open a Qt window and crashes hard (IOT instruction / core dump)
after drift correction completes.

The script sets `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg` at startup to
prevent this — no action needed if you are running the current version.

If you still see this crash after updating, you can set the variables manually
before invoking the script:

```bash
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg
conda run -n spikesort python 01_run_kilosort4.py --overwrite
```

The `--overwrite` flag is required here because the shank that crashed has an
incomplete `kilosort4/` output folder and would otherwise be skipped.
