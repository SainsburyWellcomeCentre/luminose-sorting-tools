# Kilosort4 parameters

Every key you can put under `kilosort4:` in a sorting-params file, in plain
terms. For how params files are found and merged, see
[README: Sorting-params file](../README.md#sorting-params-file).

**Contents**

- [Before you change anything](#before-you-change-anything)
- [Keys this pipeline sets for you](#keys-this-pipeline-sets-for-you)
- [Data and batching](#data-and-batching)
- [Filtering, referencing and whitening](#filtering-referencing-and-whitening)
- [Drift correction](#drift-correction)
- [Spike detection](#spike-detection)
- [Clustering and merging](#clustering-and-merging)
- [GPU memory](#gpu-memory)
- [Output](#output)
- [SpikeInterface wrapper keys](#spikeinterface-wrapper-keys)
- [Further reading](#further-reading)

---

## Before you change anything

The pipeline passes this section to SpikeInterface's
[`run_sorter("kilosort4", ...)`][si-run-sorter], which hands it to
[Kilosort][ks-github] 4.1.7. The keys accepted are exactly those in
`Kilosort4Sorter.default_params()` from SpikeInterface 0.104.3. A key that
is not in that list stops the run and prints the valid ones.

Two columns of defaults appear below:

- **KS4** is the value Kilosort4 (through SpikeInterface) uses on its own.
- **Here** is the value in `sorting_params.default.yml`, when this pipeline
  changes it. A blank means the KS4 default applies.

Kilosort's own advice is to keep the defaults unless the output shows a
specific problem. Its [parameter guide][ks-params] explains when each
setting is worth changing.

Some native Kilosort4 settings are not keys here, because SpikeInterface
fills them in from the recording: the number of channels (`n_chan_bin`),
the sampling rate (`fs`), the probe layout, and the time range (`tmin`,
`tmax`). To sort only part of a recording, slice it in SpikeInterface
instead.

## Keys this pipeline sets for you

| Key | Here | Why |
|---|---|---|
| `delete_recording_dat` | from `keep_recording_dat` | Set it in the run config. Setting it here is an error. |
| `n_jobs` | always `1` | The pipeline writes `recording.dat` itself before the sort, so Kilosort4's wrapper has nothing to parallelise; extra worker processes would each open a CUDA context. Setting it here is an error. |
| `torch_device` | `cuda` | Every sort runs on the GPU slot the pipeline assigns. KS4 default: `auto`. |
| `use_binary_file` | `true` | Sorts from `recording.dat`, so Phy can read the same file. The pipeline writes the file before the shank takes a GPU slot. With `false` no file is written and Kilosort4 reads the recording directly. |
| `clear_cache` | `true` | Frees cached GPU memory between steps. Slightly slower, fewer out-of-memory failures. KS4 default: `false`. |
| `nblocks` | `5` | See [Drift correction](#drift-correction). KS4 default: `1`. |

Leave `bad_channels` unset. The pipeline removes bad channels before
Kilosort4 sees the data, so the channel rows Kilosort4 counts are already
the good ones.

## Data and batching

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `batch_size` | `60000` | | Samples per batch: 2 s at 30 kHz. Larger batches use more GPU memory. |
| `batch_downsampling` | `1` | | Use only every Nth batch. `1` uses all of them; leave it. |
| `nt` | `61` | | Samples per spike waveform (about 2 ms at 30 kHz). Must be odd. Also sets the filter padding. |
| `nt0min` | `None` | | Sample where the waveform peak is aligned. `None` means `int(20 * nt / 61)`. |
| `shift` | `None` | | Added to the data before anything else: `data = data * scale + shift`. Only for float data. |
| `scale` | `None` | | Multiplies the data before anything else. With `shift`, aim for values roughly between -100 and +100. Not needed for int16 Neuropixels data. |
| `invert_sign` | `false` | | Flip the sign of the data, for recordings where spikes point up. |
| `artifact_threshold` | `inf` | | A batch with any absolute value above this is set to zero, as an artifact. `inf` turns it off. |

## Filtering, referencing and whitening

Kilosort4 does these steps itself, which is why the pipeline does not filter
or re-reference before sorting.

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `highpass_cutoff` | `300` | | Cut-off (Hz) of the Butterworth high-pass filter. |
| `do_CAR` | `true` | `true` | Common average reference: subtract the median across channels at each sample. |
| `whitening_range` | `32` | | Number of nearby channels used to estimate the whitening matrix, which removes noise shared between neighbouring channels. |
| `nskip` | `25` | | Use every Nth batch to estimate whitening. |

## Drift correction

The probe moves slowly relative to the brain. Kilosort4 estimates that
motion from spike positions and corrects for it.

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `do_correction` | `true` | | Turn drift correction on or off. |
| `nblocks` | `1` | `5` | Number of blocks along the probe, each with its own drift estimate. `1` is rigid (the whole shank moves together), `0` turns correction off. Kilosort adds `nblocks - 1` overlapping blocks between them. |
| `binning_depth` | `5` | | Height (µm) of the depth bins used to estimate drift. |
| `sig_interp` | `20` | | Spatial smoothness (µm) used when shifting the data to undo drift. |
| `drift_smoothing` | `[0.5, 0.5, 0.5]` | | Gaussian smoothing of the drift estimate along three axes: correlation, time (in batches) and depth (in blocks). Depth smoothing does nothing when `nblocks` is `1`. Changing the first value is not recommended. |

**Choosing `nblocks` for NP2.0.** One NP2.0 shank is about 720 µm long with
96 channels. With `nblocks: 5` each block covers about 150 µm, so each drift
estimate has fewer channels to work with. If the drift plots look noisy, or
the drift is mostly the same along the shank, try `nblocks: 1`.

## Spike detection

Kilosort4 first finds spikes with generic ("universal") templates, learns
templates from those spikes, then finds spikes again with the learned ones.

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `Th_universal` | `9` | `9` | Detection threshold for universal templates. Lower finds more, smaller spikes and more noise. `Th(1)` in Kilosort 2/3. |
| `Th_learned` | `8` | `8` | Detection threshold for learned templates. `Th(2)` in Kilosort 2/3. |
| `Th_single_ch` | `6` | | Single-channel threshold (in whitened standard deviations) for the crossings used to build universal templates. |
| `templates_from_data` | `true` | | Build universal templates from this recording rather than using built-in shapes. |
| `n_templates` | `6` | | Number of single-channel universal templates (used when `templates_from_data` is `true`). |
| `n_pcs` | `6` | | Number of single-channel principal components used as spike features. |
| `min_template_size` | `10` | | Width (µm, standard deviation) of the smallest spatial Gaussian used for universal templates. |
| `template_sizes` | `5` | | Number of template widths, as multiples of `min_template_size`. |
| `dmin` | `None` | | Vertical spacing (µm) of template centres. `None` picks it from the probe. |
| `dminx` | `32` | | Horizontal spacing (µm) of template centres. 32 µm suits NP1.0 and NP2.0. |
| `x_centers` | `None` | | Number of horizontal positions for template groups. `None` finds them from channel density. |
| `nearest_chans` | `10` | | Channels searched for a local peak during detection. |
| `nearest_templates` | `100` | | Template positions searched for a local peak during detection. |
| `max_channel_distance` | `32` | | Templates farther than this (µm) from their nearest channel are dropped. Also limits which channels are compared in clustering. |
| `max_peels` | `100` | | Matching-pursuit passes over each batch. More passes can recover more overlapping spikes. |
| `duplicate_spike_ms` | `0.25` | | Spikes from the same unit closer than this (ms) are treated as duplicates and removed. `0` turns this off. |

## Clustering and merging

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `cluster_neighbors` | `10` | | Nearest neighbours per spike in the clustering graph. Higher costs memory and time. |
| `cluster_downsampling` | `20` | | Use 1 in N spikes as landmarks when clustering. See [GPU memory](#gpu-memory). |
| `max_cluster_subset` | `25000` | | Upper limit on spikes used to build the neighbour graph per cluster centre. `None` removes the limit. See [GPU memory](#gpu-memory). |
| `cluster_init_seed` | `5` | | Random seed for the k-means++ start of clustering. Fix it for repeatable results. |
| `ccg_threshold` | `0.25` | | Allowed fraction of refractory-period violations in a cross-correlogram, relative to baseline. Used to decide splits and merges. |
| `acg_threshold` | `0.2` | | Allowed fraction of refractory-period violations in an auto-correlogram, relative to baseline. Units under it are labelled `good` in `cluster_KSLabel.tsv`. |

## GPU memory

`cluster_downsampling` and `max_cluster_subset` decide how many spikes the
clustering step holds in GPU memory at once, so they are the main levers on
memory use. Lowering their quality (a higher `cluster_downsampling`, a
lower `max_cluster_subset`) uses less memory but can make clusters worse.

The pipeline never changes them for you. When a shank runs out of GPU
memory, it is retried later with the same values
([details](architecture.md#oom-retries)). You may set them yourself; the
run log then records them as a user override.

Other keys that raise memory use: `batch_size`, `cluster_neighbors`,
`nearest_templates` and `max_peels`.

## Output

| Key | KS4 | Here | What it does |
|---|---|---|---|
| `save_extra_vars` | `false` | `false` | Also save `tF` (per-spike features) and `Wall` (template weights). Large. |
| `save_preprocessed_copy` | `false` | | Save the filtered, whitened, drift-corrected data as `temp_wh.dat` and point Phy at it. Costs another file about the size of `recording.dat`. |
| `position_limit` | `100` | | Largest distance (µm) between channels used to estimate spike positions after sorting. Does not change the sort. |

## SpikeInterface wrapper keys

These come from SpikeInterface, not from Kilosort4.

| Key | Default | What it does |
|---|---|---|
| `skip_kilosort_preprocessing` | `false` | Skip Kilosort4's own filtering, referencing and whitening. Only for data you have already preprocessed; this pipeline has not. |
| `keep_good_only` | `false` | Return only `good` units to SpikeInterface. The files on disk are not affected. |
| `chunk_duration` | `1s` | Chunk size for writing `recording.dat`. Set `spikeinterface.chunk_duration` instead, which the pipeline passes on. |
| `progress_bar` | `true` | Show a progress bar while writing `recording.dat`. |
| `pool_engine`, `mp_context`, `max_threads_per_worker` | SpikeInterface defaults | Parallel-writing settings. Leave them; writing runs with one worker anyway. |

## Further reading

- [Kilosort parameter guide][ks-params]: when and how to change each setting
- [Kilosort documentation][ks-docs] and [source code][ks-github]
- Pachitariu, Sridhar, Pennington & Stringer (2024),
  [Spike sorting with Kilosort4][ks-paper], *Nature Methods*
- [SpikeInterface sorters module][si-sorters]

[ks-github]: https://github.com/MouseLand/Kilosort
[ks-docs]: https://kilosort.readthedocs.io/en/latest/
[ks-params]: https://kilosort.readthedocs.io/en/latest/parameters.html
[ks-paper]: https://www.nature.com/articles/s41592-024-02232-7
[si-sorters]: https://spikeinterface.readthedocs.io/en/stable/modules/sorters.html
[si-run-sorter]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.sorters.run_sorter
