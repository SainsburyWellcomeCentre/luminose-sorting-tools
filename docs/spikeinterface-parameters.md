# SpikeInterface parameters

Every key you can put under `preprocessing:` and `spikeinterface:` in a
sorting-params file, in plain terms. These control the steps
[SpikeInterface][si-docs] 0.104.3 runs before Kilosort4. For how params
files are found and merged, see
[README: Sorting-params file](../README.md#sorting-params-file).

**Contents**

- [Defaults](#defaults)
- [`preprocessing` section](#preprocessing-section)
- [Bad-channel options](#bad-channel-options)
- [`spikeinterface` section](#spikeinterface-section)
- [Further reading](#further-reading)

---

## Defaults

These are the values in `sorting_params.default.yml`. Copy only the keys
you want to change into your own file.

```yaml
preprocessing:
  phase_shift: true
  bad_channels:
    method: coherence+psd
    seed: 42
  bad_channel_filter:
    freq_min: 300
    freq_max: 9000
  min_good_channels: 10

spikeinterface:
  n_jobs: null
  chunk_duration: 1s
```

## `preprocessing` section

| Key | Default | What it does |
|---|---|---|
| `phase_shift` | `true` | Run [`phase_shift`][si-phase-shift]. An NP2.0 probe reads its channels in turn rather than all at once; this moves every channel onto the same sample times, so a spike lines up across channels. Keep it on for Neuropixels. |
| `bad_channels` | see below | Options passed to [`detect_bad_channels`][si-bad-ch], which runs once per shank. Any of its keyword arguments is accepted ([list](#bad-channel-options)). |
| `bad_channel_filter` | `freq_min: 300`, `freq_max: 9000` | Band-pass (Hz) applied to a copy of the data used only for bad-channel detection. Kilosort4 still gets the unfiltered data. |
| `min_good_channels` | `10` | A shank with fewer good channels than this is skipped, not sorted. |

Why detection runs per shank: channels on different shanks record
different signals, so comparing them as one probe marks most channels as
bad.

## Bad-channel options

These are the keyword arguments of SpikeInterface's
[`detect_bad_channels`][si-bad-ch]. The pipeline sets `method` and `seed`;
the rest use SpikeInterface's defaults unless you add them.

**Choosing the method**

| `method` | What it finds |
|---|---|
| `coherence+psd` | Default. The [IBL][ibl-repro] method. Labels channels `dead`, `noise` or `out` (outside the brain). |
| `std` | `noise` only: channels whose standard deviation is far above the median channel. |
| `mad` | Like `std`, using the median absolute deviation instead. |
| `neighborhood_r2` | Channels poorly correlated with their spatial neighbours. Tuned for LFP, not spikes. |

**General options**

| Key | Default | What it does |
|---|---|---|
| `seed` | `42` here (SI: `None`) | Seed for picking random chunks. Fixed so reruns give the same bad channels. |
| `num_random_chunks` | `100` | Number of random chunks of data to analyse. More chunks give more stable results. |
| `chunk_duration_s` | `0.3` | Length of each chunk, in seconds. |
| `highpass_filter_cutoff` | `300` | High-pass (Hz) applied if the data is unfiltered. Not used here, because `bad_channel_filter` already filters the copy. |
| `direction` | `y` | Which probe axis is depth. |

**`coherence+psd` options**

| Key | Default | What it does |
|---|---|---|
| `dead_channel_threshold` | `-0.5` | Similarity to neighbouring channels below which a channel is `dead`. |
| `noisy_channel_threshold` | `1.0` | Coherence above which a channel can be `noise` (it must also pass `psd_hf_threshold`). |
| `psd_hf_threshold` | `0.02` | Power (µV²/Hz) at high frequencies above which a channel can be `noise`. IBL suggests 0.02 for AP data, 1.4 for LFP. |
| `nyquist_threshold` | `0.8` | Fraction of the Nyquist frequency above which power is measured for `psd_hf_threshold`. |
| `outside_channel_threshold` | `-0.75` | Coherence threshold for marking a run of channels at the probe's end as `out`. |
| `outside_channels_location` | `top` | Where `out` channels may be: `top`, `bottom` or `both`. `top` is the end farthest from the tip. |
| `n_neighbors` | `11` | Neighbouring channels used for the median comparison. Must be odd. |
| `welch_window_ms` | `10.0` | Window length (ms) for the power spectrum estimate. |
| `channel_filters` | `None` | Only report bad channels with these labels, for example `[dead, noise]` to keep `out` channels. |

**Other methods**

| Key | Default | Used by | What it does |
|---|---|---|---|
| `std_mad_threshold` | `5` | `std`, `mad` | A channel above this many times the median is `noise`. |
| `neighborhood_r2_threshold` | `0.9` | `neighborhood_r2` | Correlation (R²) with neighbours below which a channel is bad. |
| `neighborhood_r2_radius_um` | `30.0` | `neighborhood_r2` | Distance (µm) within which channels count as neighbours. |

## `spikeinterface` section

These set SpikeInterface's global job options in the main process, which
reads the raw data and detects bad channels.

| Key | Default | What it does |
|---|---|---|
| `n_jobs` | `null` | Worker processes for reading data. `null` means the smaller of 8 and the CPUs this process may use (on SLURM, the job's cores). |
| `chunk_duration` | `1s` | How much data each worker reads at a time, for example `1s` or `500ms`. Also used for writing `recording.dat`. |

`n_jobs` does not apply to writing `recording.dat`. The pipeline writes
that file in the main process, before the shank takes a GPU slot, with
threads: the CPUs divided by the number of shanks being written or sorted
at once. Threads give the same bytes as one worker
([benchmarks](benchmarks.md#writing-recordingdat)), and the write opens no
CUDA context.

## Further reading

- [SpikeInterface documentation][si-docs] and [source code][si-github]
- [Preprocessing module][si-preprocessing], including phase shift and
  bad-channel detection
- [IBL spike sorting pipeline][ibl-whitepaper], which describes the
  `coherence+psd` method

[si-docs]: https://spikeinterface.readthedocs.io/en/stable/
[si-github]: https://github.com/SpikeInterface/spikeinterface
[si-preprocessing]: https://spikeinterface.readthedocs.io/en/stable/modules/preprocessing.html
[si-phase-shift]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.preprocessing.phase_shift
[si-bad-ch]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.preprocessing.detect_bad_channels
[ibl-repro]: https://www.internationalbrainlab.com/repro-ephys
[ibl-whitepaper]: https://doi.org/10.6084/m9.figshare.19705522
