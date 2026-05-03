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
| GPU | NVIDIA GeForce RTX 3080 (10 GiB VRAM) |
| Conda env | `spikesort` |
| SpikeInterface | 0.104.3 |
| Kilosort4 | 4.1.7 |
| PyTorch / CUDA | 2.11.0 / 13.0 |

> **One GPU, one instance.** Running two copies of the script simultaneously
> splits VRAM between them and causes CUDA out-of-memory during Kilosort4's
> clustering phase.  Use `tmux` (see Quick start) to run a single background
> session.  The script writes a per-session `.sort.lock` file and will refuse
> to start a duplicate sort of the same session.

---

## First-time setup

Before sorting for the first time, verify that your environment is correctly
configured and that all data paths are accessible:

```bash
conda run -n spikesort python 00_check_environment.py
```

This checks GPU/CUDA availability, SpikeInterface and Kilosort4 versions, data
paths, and discovers all sortable sessions.  Fix any red items before
proceeding.  The script exits with code 1 if a required component is missing.

---

## Quick start

```bash
# 1. Validate preprocessing without running Kilosort4 (~1 min per session)
conda run -n spikesort python 01_run_kilosort4.py --dry-run

# 2. Sort all sessions (run inside tmux — takes 3–6 h total)
tmux new -s sorting
conda run -n spikesort python 01_run_kilosort4.py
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

Verifies GPU, CUDA, SpikeInterface, Kilosort4, data paths, and session
discovery.  Run this first after any package change or when troubleshooting.

```bash
conda run -n spikesort python 00_check_environment.py
```

---

### `01_run_kilosort4.py` — main sorting pipeline

```bash
# Dry-run: validate preprocessing only (no sorting launched)
conda run -n spikesort python 01_run_kilosort4.py --dry-run

# Full sort — all sessions × 4 shanks
conda run -n spikesort python 01_run_kilosort4.py

# Sort one specific session only
conda run -n spikesort python 01_run_kilosort4.py \
    --session LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31

# Re-sort shanks that already have completed output (e.g. after tuning KS4_PARAMS)
conda run -n spikesort python 01_run_kilosort4.py --overwrite
```

**Flags:**

| Flag | Effect |
|---|---|
| `--dry-run` | Load data, apply preprocessing, detect bad channels, then stop.  No Kilosort4 launched. |
| `--session NAME` | Process only the named session folder (exact folder name). |
| `--overwrite` | Re-sort shanks that already have a completed `kilosort4/` output folder.  Without this flag, already-sorted shanks are skipped. |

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
| `batch_size` | `60000` | 2 s per GPU batch at 30 kHz.  Reduce to `30000` if out-of-memory. |
| `delete_recording_dat` | `True` | Removes the ~75 GB/shank temp binary after sorting |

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

## Typical run times (RTX 3080, ~4 h recordings)

| Step | Time per session |
|---|---|
| Phase shift (lazy, no I/O) | < 1 s |
| Bad channel detection × 4 shanks | ~2 min |
| Kilosort4 per shank (~90 ch, 4 h recording) | ~1–4 h |
| **Total per session** | **~5–16 h** |
| **All 3 sessions** | **~15–50 h** |

---

## Troubleshooting

### `CUDA out of memory` during clustering / `FAIL Shank N`

The most common cause is **two script instances running simultaneously** for the
same session.  Each sort uses ~6–7 GiB of the RTX 3080's 10 GiB VRAM; two
concurrent sorts exceed VRAM during Kilosort4's clustering phase.

Check for duplicate processes:

```bash
ps aux | grep 01_run_kilosort4
```

Kill any duplicate and re-run with `--overwrite` to restart the interrupted shank:

```bash
kill <duplicate-pid>
conda run -n spikesort python 01_run_kilosort4.py --overwrite
```

The script now writes a `.sort.lock` file per session and will print a `SKIP`
warning instead of starting a duplicate sort.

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
