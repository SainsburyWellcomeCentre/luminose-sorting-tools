# Benchmarks

Measured speed, GPU memory and host memory of the pipeline, and what they
mean for settings. For usage see the [README](../README.md); for how the
scheduler works see [architecture.md](architecture.md).

**Contents**

- [Setup](#setup)
- [Results](#results)
- [What this means for settings](#what-this-means-for-settings)
- [Re-measuring](#re-measuring)

---

## Setup

Measured on 2026-11-30/12-01 with SpikeInterface 0.104.3 and Kilosort4 at
the defaults in `sorting_params.default.yml`. Runs A–D used the earlier
scheduler (one slot per GPU in auto mode, `recording.dat` written inside the
sort process); run E used the current one (memory-budget slots,
`recording.dat` written with threads before the GPU slot).

| | |
|---|---|
| Machine | Workstation, NVIDIA RTX PRO 5000 (72 GB), 48 CPU cores, 122 GB RAM |
| Storage | Raw data and output on local NVMe SSDs |
| Recording | NP2.0 4-shank, 384 channels, 3.65 h, 303 GB raw |
| Good channels | 85–94 of 96 per shank (2–11 % bad) |

The same shanks were sorted four times:

| Run | Shanks sorted at once (`--max-parallel`) | Shanks |
|---|---|---|
| A | 4 | 0, 1, 2, 3 |
| B | 1 | 0, 2 |
| C | 1 | 0 |
| D | 2 | 0, 2 |
| E | auto (4) | 0, 1, 2, 3 |

GPU memory was sampled every 2 s with `nvidia-smi` per process. That
figure includes the CUDA context of about 0.5 GiB, so it is what a GPU
must really have free.

## Results

### Time

Every run finished without an out-of-memory error.

| Shanks at once | Wall time | Effective time per shank |
|---|---|---|
| 1 | 53 min per shank | 53 min |
| 2 | 1 h 10 min for 2 shanks | 35 min |
| 4 | 1 h 30 min for the whole session | 23 min |

For the whole 4-shank session that is about 3.5 h one at a time, 2.3 h two
at a time and 1.5 h four at a time: **2.35× faster with 4 at once**.

Run E, with the current scheduler in auto mode, sorted the whole session in
**1 h 19 min** (exit 0, 4/4 shanks): it chose 4 at once on the 72 GB GPU
by itself, wrote the four `recording.dat` files in parallel in 5.0–5.1 min
(12 threads each, 222–243 MB/s per file), then sorted them in 66–73 min.
That is 2.7× faster than the old auto mode (3.5 h) and 1.14× faster than
run A.

One shank sorted alone spends its 53 min like this:

| Step | Time | Uses the GPU |
|---|---|---|
| Bad-channel detection (whole probe, all shanks) | ~30 s | no |
| Writing `recording.dat` (phase shift, bad channels removed) | 14 min | no; held a GPU slot in runs A–D, not in run E |
| Kilosort4 drift correction | 18 min | yes |
| Kilosort4 spike extraction with universal templates | 17 min | yes |
| Clustering, second extraction, final clustering | ~4 min | yes |

Sharing the GPU slows each sort down, but less than the extra sorts add:

| Kilosort4 drift correction | 1 at once | 2 at once | 4 at once |
|---|---|---|---|
| Time per sort | 1094 s | 1530 s | 2050 s |
| Throughput vs. 1 at once | 1× | 1.43× | 2.13× |

The reason is that a single Kilosort4 sort barely uses the GPU:

| Shanks at once | Mean GPU use while sorting | Median power |
|---|---|---|
| 1 | 24 % | 133 W |
| 2 | 36 % | — |
| 4 | 53 % | 213 W |

- With one sort, the Kilosort4 process keeps one CPU core at 100 %; much of
  its time is single-threaded Python, not GPU work.
- At 4 at once the GPU was still only half busy. More than 4 at once was
  not measured.

### GPU memory

Peak GPU memory per sort was well below the old 10 GiB default:

| Shank | Spikes found | Peak alone | Peak while sharing |
|---|---|---|---|
| 0 | 5.7 M | 2.9 GiB | 2.9 GiB |
| 1 | 4.7 M | — | 2.7 GiB |
| 2 | 2.7 M | 4.0 GiB | 3.9 GiB |
| 3 | 7.9 M | — | 4.1 GiB |

Run E measured itself (each sort process samples its own `nvidia-smi`
entry every 2 s and records `peak_vram_gib` in `preprocessing_report.json`):
2.9, 2.6, 3.8 and 3.9 GiB for shanks 0–3, the same as above. With 4 sorts
plus the desktop the GPU peaked at 10.6 GiB in total, and it was 51 % busy
on average.

- A sort's peak does not change when other sorts share the GPU.
- Kilosort4's own log ("Max alloc") reports 2.4–3.2 GB; the difference is
  the CUDA context and PyTorch's cache.
- With 4 sorts plus the desktop, the GPU used 11.2 GiB in total.
- In runs A–D the main pipeline process held a CUDA context of 0.33 GiB
  for the whole run, from detecting the GPUs. It now reads free memory with
  `nvidia-smi` and holds none.

### Host memory and CPU

- Each sort process peaked at 3.1–7.5 GiB RAM (run E: 5.8, 5.8, 5.8,
  7.5 GiB); the main process at 1.4 GiB.
- Each sort process uses about one CPU core while Kilosort4 runs, and about
  1.3 cores while it writes `recording.dat`.

### Writing `recording.dat`

The Kilosort4 wrapper writes the file with one worker (`kilosort4.n_jobs`
is fixed to 1). The pipeline now writes it itself, with threads, before the
shank takes a GPU slot. Writing 300 s of one shank with other settings
gave:

| Workers | Speed | Same bytes as 1 worker |
|---|---|---|
| 1 | 79–92 MB/s | — |
| 8 processes | 266 MB/s | yes |
| 8 threads | 524–537 MB/s | yes |
| 16 threads | 807 MB/s | yes |

- On local NVMe the write is limited by the CPU (the phase shift), not by
  the disk.
- Run E wrote all 4 shanks at once with 12 threads each: 5 min per shank
  instead of 14, about 0.9 GB/s of output in total.
- Each shank's write reads every row of the raw file, all 384 channels, so
  on slower storage such as Ceph disk reads may set the limit instead. Not
  yet measured there; `dat_write_s` in each report records it.

### Quality

Sharing a GPU does not change the results beyond Kilosort4's normal
run-to-run variation. Shank 0 was compared across runs with
SpikeInterface's [`compare_two_sorters`][si-compare] (`delta_time=0.4` ms,
`match_score=0.5`):

| Pair | Units matched at ≥ 0.8 agreement | Median agreement of good units |
|---|---|---|
| Alone vs. alone (same settings, sorted twice) | 61 | 0.90–0.92 |
| 4 at once vs. alone | 68–73 | 0.93–0.94 |
| 2 at once vs. 4 at once | 59 | 0.93 |

- Kilosort4 on a GPU does not give identical results when run twice. The
  same shank gave 47–54 "good" units over four runs, and 100–108 units in
  total. Run E gave 107 units on shank 0 (the earlier outputs had been
  deleted, so only the count could be compared).
- So re-sorting a shank gives a different but equivalent set of units.
  Keep the outputs you curate rather than expecting a re-sort to reproduce
  them.

## What this means for settings

- **`vram_per_sort_gib: 8`** (default).
  - That is about twice the largest measured peak (4.1 GiB). It leaves room
    for longer sessions and shanks with more spikes.
  - A sort that runs out of memory while sharing a GPU is retried alone at
    the same settings, so a tight budget costs time, never quality.
  - 12 was considered and rejected: it would sort only 1 shank at once on a
    24 GB GPU instead of 2, and 3 instead of 4 on a 48 GB GPU.
  - Each run prints its largest measured peak; keep the budget at about
    twice that.
- **`max_sorts_per_gpu: 4`.** Throughput still rose from 2 to 4 at once and
  the GPU was only half busy at 4, but more than 4 was not measured. Raise
  it only after measuring.
- **Small GPUs (6–8 GB) work.** They get one slot, sort one shank at a
  time, and the next shank's `recording.dat` is written while the current
  one sorts. On this data a shank needs 3–4 GiB. `min_gpu_gib: 5` keeps
  smaller GPUs out.
- **Host:** `ram_per_sort_gib: 8` (measured peak 7.5 GiB) and 2 CPU cores
  per sort, plus about 2 GiB for the main process. The SLURM defaults
  (`--cpus-per-task 8`, `--mem 64G`) allow 4 at once.

## Re-measuring

Measure again when the pipeline's scheduling, Kilosort4 or SpikeInterface
versions, or the type of recording change:

1. Sort one session with `--max-parallel 1` and again in auto mode (or with
   the number you want to use), into a scratch `output_path`.
2. Read each attempt's `dat_write_s`, `sort_s`, `peak_vram_gib` and
   `peak_rss_gib` from `preprocessing_report.json`, and the "Measured" line
   at the end of the run. For GPU totals and utilisation, also sample
   `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv` every
   few seconds.
3. Read the stage times and "Max alloc" lines from each shank's
   `sorter_output/kilosort4.log`.
4. Compare shanks between runs with `compare_two_sorters` on
   `spikeinterface.extractors.read_kilosort(<sorter_output>)`.
5. Update this file.

[si-compare]: https://spikeinterface.readthedocs.io/en/stable/modules/comparison.html
