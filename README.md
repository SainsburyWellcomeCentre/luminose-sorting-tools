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
| Acquisition | Open Ephys Binary (`.oebin` / `.dat`) |
| GPU(s) | Any NVIDIA GPU with ≥10 GiB VRAM; auto-scales to multi-GPU |
| Reference dev box | NVIDIA GeForce RTX 3080 (10 GiB VRAM) |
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
- **Quality is never reduced pre-emptively, on any GPU size.** First-attempt
  parameters always use Kilosort4's recommended quality defaults
  (`cluster_downsampling=20`, `max_cluster_subset=25000`) — even on a 10 GiB
  card.  The reactive OOM-retry tiers (see `KS4_OOM_RETRY_TIERS`) only
  fire after a real CUDA OOM, so unit-isolation quality is preserved on
  every shank that fits at quality defaults.

> **One instance per GPU set.** Running two copies of the script
> simultaneously on the same GPU(s) splits VRAM and causes CUDA OOM during
> clustering.  The script writes a per-session `.sort.lock` file and will
> refuse to start a duplicate sort.  If you have several GPUs, you can split
> them between two parallel script instances by setting
> `CUDA_VISIBLE_DEVICES` differently per instance.

---

## First-time setup

Before sorting for the first time, copy the example config and point it at
your data:

```bash
cp config.example.yml config.yml
$EDITOR config.yml          # set animals, raw_data_path, output_path, slurm
```

Then verify that your environment is correctly configured and that all data
paths are accessible:

```bash
conda run -n spikesort python 00_check_environment.py -f config.yml
```

This checks GPU/CUDA availability, SpikeInterface and Kilosort4 versions, the
per-animal data paths, and discovers all sortable sessions.  Fix any red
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
```

| Field | Purpose |
|---|---|
| `animals` | List of animal IDs to process.  Each is sorted in turn. |
| `raw_data_path` | Path template for raw Open Ephys data.  `{animal}` is substituted per-animal at runtime. |
| `output_path` | Path template for Kilosort4 outputs.  `{animal}` is substituted per-animal. |
| `slurm` | `true` on the SWC HPC; `false` on a local workstation.  Affects only the end-of-run failure panel — local users get suggestions to retry on a bigger GPU or move to the cluster; cluster users get suggestions to request a larger-VRAM partition. |
| `max_parallel` | Default concurrency.  Overridden by the `--max-parallel` CLI flag if given. |

`{animal}` is optional in the path templates.  If it isn't present, the
template is shared across animals and discovery filters session folders by
`<animal>_*` prefix to avoid re-running the same sessions for each animal.

YAML and JSON are both accepted (auto-detected by file extension).  YAML
requires PyYAML (`pip install pyyaml`); the JSON form is stdlib-only.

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
| `--session NAME` | Process only the named session folder (exact folder name). |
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
| `delete_recording_dat` | `True` | Removes the ~75 GB/shank temp binary after sorting |

**Quality defaults are never reduced pre-emptively.** Every first attempt —
regardless of GPU size — runs at Kilosort4's recommended quality settings
(`cluster_downsampling=20`, `max_cluster_subset=25000`).  Only after a real
CUDA OOM does the script retry the same shank in a fresh subprocess on the
same GPU with progressively reduced clustering landmarks.  Three retry tiers
are defined in `KS4_OOM_RETRY_TIERS`:

| Tier | `cluster_downsampling` | `max_cluster_subset` |
|---:|---:|---:|
| 1 | 40 | 10 000 |
| 2 | 80 |  5 000 |
| 3 | 160 |  2 500 |

Each tier roughly halves peak clustering VRAM at an additional modest
accuracy cost.  On any GPU large enough to fit a sort at quality defaults,
no tier ever fires and clustering quality is unchanged.  See the
troubleshooting section below for background.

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
clustering phase (`kmeans_plusplus` / `assign_iclust`).  Two design choices
mitigate this:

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
- **Reactive multi-tier OOM retry.** First-attempt sorts always use
  Kilosort4's recommended quality defaults (`cluster_downsampling=20`,
  `max_cluster_subset=25000`) — quality is never reduced pre-emptively, on
  any GPU size.  Only on a real CUDA OOM does the script retry the same
  shank in a fresh subprocess on the same GPU with progressively reduced
  clustering landmarks: tier 1 (`cluster_downsampling=40`, `max_cluster_subset=10000`),
  tier 2 (`80, 5000`), tier 3 (`160, 2500`) — defined as `KS4_OOM_RETRY_TIERS`
  at the top of `01_run_kilosort4.py`.  These parameters control how many
  spikes are used as clustering landmarks; reducing them is the only thing
  that reliably shrinks the peak clustering allocation.  `batch_size` is
  **not** retried because it only affects preprocessing/spike detection,
  not clustering.  On any GPU big enough to fit a sort at quality defaults,
  no tier ever fires and clustering quality is unchanged.
- **Three-layer deferred-retry safety net.**
  - **Layer 1 — in-attempt tier walk.** A single sort_shank call walks
    `KS4_OOM_RETRY_TIERS` on each OOM, retrying the same shank in a fresh
    subprocess on the same GPU with progressively reduced clustering
    landmarks.
  - **Layer 2 — within-session serial retry.** If layer 1 still OOMs in
    the parallel pass, the shank is marked `oom_deferred`.  After the
    session's parallel pass joins, a serial retry runs with full per-GPU
    VRAM (no contention from peer shanks).
  - **Layer 3 — cross-session retry.** If layer 2 also OOMs, the shank
    *stays* `oom_deferred`.  After every other shank in the entire run
    has finished — i.e. when the GPU is at its absolute maximum free
    VRAM — `cross_session_oom_retry()` polls for free VRAM (best-effort
    target ≥ 95% of the largest GPU's total), picks the GPU with the
    most free memory, and retries each remaining shank one final time.
    Only OOMs that persist through all three layers appear as `FAILED`
    in the final summary.

  The script never exits early due to a CUDA OOM; it always continues to
  the next session/shank, and the final cross-session pass guarantees
  that every shank that *can* fit on the available hardware will get a
  retry attempt under the most favourable VRAM conditions of the run.

If a shank still OOMs after all three layers on a small card, edit
`KS4_OOM_RETRY_TIERS` in `01_run_kilosort4.py` to add a more aggressive
tier (e.g. `cluster_downsampling=320, max_cluster_subset=1000`) — or move
that shank to a larger-VRAM machine, where it will sort at quality
defaults instead.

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
