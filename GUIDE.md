# PyEnvSeis user guide

PyEnvSeis estimates seismic spectra and reproduces a fluvial model inversion
workflow from R's **eseis** 0.8.1. The project is named PyEnvSeis. Use
`fluvialseis` as the pip distribution and Python import name.

## Install

Use CPython 3.12, 3.13 or 3.14. From the PyEnvSeis checkout, create a virtual
environment and install the package. On Windows, activate it with
`.venv\Scripts\activate` in Command Prompt.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -c "from importlib.metadata import version; print(version('fluvialseis'))"
```

The local preview reports `0.1.0a5`. If you already have the built wheel,
run `python -m pip install /path/to/fluvialseis-0.1.0a5-py3-none-any.whl`
in your environment. The package uses NumPy and SciPy. R is only needed to
regenerate R reference results.

## Read a MiniSEED recording

Install the reader with `python -m pip install ".[miniseed]"`. Check the
recording's processing history before choosing the units. For a file already
calibrated in micrometres per second, use the following example.

```python
from fluvialseis import read_velocity_mseed

trace = read_velocity_mseed("velocity.mseed", units="um/s")
print(trace.trace_id, trace.start_time_utc, trace.sample_rate_hz, trace.provenance)
velocity_m_s = trace.samples_m_s
```

The reader multiplies `um/s` by 10⁻⁶ once. For `m/s`, it leaves the values
unchanged. Applying that factor twice lowers the plotted power by 120 dB.
Each file must contain a single continuous trace. For a recording split
across files, use the collection reader below.

For `units="counts"`, supply `inventory` as an ObsPy Inventory or a local
StationXML path. The matching response must span the recording and agree
with its sample rate. Set `pre_filt` to four increasing frequencies in Hz
between zero and Nyquist. Choose the inner pair to cover the analysis band
within the instrument's usable range. ObsPy removes the mean, tapers 5%,
and removes the response to velocity without water-level clipping. Review
the conversion and edge effects before interpreting the spectrum.

### Read a folder or ZIP

Change the path and declare the units of the input samples. The following
example assumes a folder of calibrated m/s files from one channel.

```python
from fluvialseis import read_velocity_segments

segments = read_velocity_segments("recordings", units="m/s")
for index, segment in enumerate(segments):
    seconds = segment.samples_m_s.size / segment.sample_rate_hz
    print(index, segment.trace_id, segment.start_time_utc, seconds)
```

You can also pass one ZIP or a single MiniSEED file. The reader scans a
folder's immediate `.mseed` and `.zip` files and reads MiniSEED members
inside ZIPs without extracting them. It orders traces by UTC header time,
skips byte-identical copies with a warning and rejects conflicting overlaps
or mixed trace IDs and rates. A gap starts a new segment. Analyze each
segment separately so that no spectral window crosses a gap.

For counts, supply the same inventory and prefilter arguments as above.
The reader joins adjacent samples before removing the response. A single
response epoch must cover each segment. Process separate acquisition
settings independently. For large data sets, use smaller batches with
explicit boundaries. The reader holds the decoded traces in memory and
limits individual files and ZIPs to 512 MiB, with a 2 GiB total limit on
uncompressed waveform files, including duplicates.

### Estimate velocity power after resampling

Use this path only for recordings on the original instrument output scale
that were downsampled with the default Fourier Hann window in ObsPy.
Confirm the processing history first. The example uses a 350 Hz recording
and the 1,000 Hz response for the original channel and recording date.
Change both paths to your local files.

```python
import numpy as np
from fluvialseis import read_resampled_velocity_psd

segments = read_resampled_velocity_psd(
    "recordings.zip",
    inventory="station.xml",
    units="counts",
    native_rate_hz=1000,
    resampling="obspy_hann",
    window_seconds=2,
    frequency_range_hz=(1, 100),
)
for segment in segments:
    psd = segment.psd
    band = (psd.frequency_hz >= 80) & (psd.frequency_hz <= 100)
    mean_density = psd.power[:, band].mean(axis=1)
    print(segment.start_time_utc, np.median(mean_density), "(m/s)²/Hz")
```

Each row contains the one-sided velocity power density of one complete
nonoverlapping window. Divide `psd.start_samples` by `segment.sample_rate_hz`
for seconds since the start of that segment. The example averages linear
density across frequency, then takes the median over time. Integrating
density across a band would give power in (m/s)².

The reader detrends each window and applies a Hann taper before estimating
power. Separately, it accounts for the **earlier resampling**. At frequency
`f` Hz, it divides the measured density by
`abs(R_vel(f))² × cos(πf / native_rate_hz)⁴`, where `R_vel` is the
StationXML response for velocity. The cosine term is the square
of the amplitude weight `cos²(πf / native_rate_hz)`. No fitted gain is used.

Choose a positive band strictly below the delivered Nyquist frequency and
within the instrument’s usable range. The correction assumes matching
Fourier grids and no other filtering or gain changes. It estimates power
within the retained band. It cannot restore missing high frequencies,
phase or the original waveform. For samples already converted to ground
velocity, use `windowed_psd` directly. For native counts, use the
response removal and prefilter described above.

## Choose the spectrum convention

For a conventional one-sided velocity PSD, pass calibrated ground velocity in
m/s to `periodogram` or `windowed_psd`. Power is in (m/s)²/Hz and the frequency
axis uses the actual FFT bins.

```python
import numpy as np
from fluvialseis import periodogram

fs = 256
t = np.arange(1024) / fs
velocity = 2e-6 * np.sin(2 * np.pi * 32 * t)
psd = periodogram(velocity, sample_rate_hz=fs, window="boxcar", detrend=False)
assert psd.frequency_hz[np.argmax(psd.power)] == 32
```

To replay an R workflow, use `eseis_spectrum` or `eseis_spectrogram`. The
historical R convention uses a linear detrend, a split-cosine taper and FFT
padding. It keeps the positive FFT bins, normalizes power using sample
frequency 1, then labels the output from zero to Nyquist. The raw result
exposes both `frequency_hz` for those labels and `fft_frequency_hz` for the
transform bins. Keep observations and model inputs in an explicitly defined
common convention when interpreting a fit.

## Compare a series of spectra

`windowed_psd` computes a PSD for each complete window, with explicit window
and step lengths in samples. It returns window starts as sample indices. NaN,
infinite, and masked samples invalidate any window that contains them. You can
use `regrid_spectrogram` to interpolate linear power within the observed band.

Pass `fit_catalogue` the observation, a shared frequency axis in Hz, an ordered
list of candidate IDs, and a matrix of positive linear powers with one row per
candidate. Both sides must use the same PSD units and normalization. The
function selects the candidate with the lowest across-frequency RMSE in dB
and returns that score separately from the per-frequency absolute residuals.
It also reports the score margin to the runner-up. Invalid or nonpositive
observed windows have no match. On an exact tie, the first candidate wins.

```python
import numpy as np

from fluvialseis import fit_catalogue, regrid_spectrogram, windowed_psd

sample_rate_hz = 256
time_s = np.arange(1024) / sample_rate_hz
velocity_m_s = 2e-6 * np.sin(2 * np.pi * 32 * time_s)
observed = windowed_psd(
    velocity_m_s, sample_rate_hz=sample_rate_hz, window_samples=256, step_samples=128
)
observed = regrid_spectrogram(observed, [31, 32, 33])
reference = np.array([1.0, 4.0, 1.0]) * (1e-12 / 3)
fit = fit_catalogue(
    observed,
    frequency_hz=observed.frequency_hz,
    candidate_ids=["reference", "double power"],
    candidate_power=np.vstack([reference, 2 * reference]),
)
assert fit.candidate_ids == ("reference",) * 7
```

A catalogue match describes spectral agreement. Interpreting a match as water
depth or sediment transport requires a validated forward model, site parameters,
and independent field measurements.

## Compare short and long windows

For a continuous velocity trace longer than 600 seconds with coverage
through 120 Hz, the two calculations serve different purposes.

```python
from fluvialseis import band_mean_db, eseis_spectrogram, sample_candidates

welch = eseis_spectrogram(
    trace.samples_m_s,
    sample_rate_hz=trace.sample_rate_hz,
    window_seconds=180,
    overlap=0.5,
    subwindow_seconds=60,
    subwindow_overlap=0.5,
)
raw = eseis_spectrogram(
    trace.samples_m_s,
    sample_rate_hz=trace.sample_rate_hz,
    window_seconds=600,
    overlap=0,
)
low_band_db = band_mean_db(raw, frequency_range_hz=(5, 10))
rows = sample_candidates(1000, h_w=(0.2, 2), q_s=(0, 5 / 2650), seed=2416)
```

For the short-window view, eseis averages four linear powers before
converting to dB. The 60-second segments start at 0, 30, 60 and 90 seconds.
A segment ending exactly at 180 seconds is omitted. The same boundary rule
applies to the outer windows.

Use the 600-second periodograms for inversion. Calculate band means before
clipping. Each mean averages the dB values at the original frequency labels
inside the band, including both endpoints. For a single smoothed spectrum,
`eseis_spectrum(..., smoothing_bins=500)` averages linear power across
frequency bins before you take `10 * np.log10(spectrum.power)`.

The sampled rows can replace the fixed candidates below. The example
divides a mass flux per unit width by sediment density to obtain m²/s.
Save the ordered rows for comparisons across languages. R and NumPy draw
different sequences even with the same seed.

### Choose an ordered candidate grid

Use `candidate_grid` to compare the same flux values at each water depth.
Unlike random sampling over a range, a grid includes every value you supply.
This example converts mass flux per unit width in kg/(m·s) to volumetric
flux per unit width in m²/s using a sediment density of 2,650 kg/m³.

```python
import numpy as np
from fluvialseis import candidate_grid

mass_flux = np.array([0, 0.5, 2.5, 5])
rows = candidate_grid(h_w=[1.2, 0.8, 0.5, 0.2], q_s=mass_flux / 2650)
assert len(rows) == 16
assert rows[8].candidate_id == "grid-9"
assert (rows[8].h_w, rows[8].q_s) == (0.5, 0.0)
```

Pass `candidates=rows` to `build_catalogue` in place of the five fixed
candidates below. The example assertions below refer to the five-row case.
Flux varies fastest. Each axis keeps its supplied order, including descending
or uneven spacing. The first row wins an exact tie. IDs mark positions, so
save the ordered axes and units with your results.

Supply a nonempty sequence of distinct finite values for each axis. Depths
must be positive and fluxes nonnegative. A one-value axis fixes that parameter.
The turbulence model in `build_catalogue` also requires `h_w > 1.5 * d_s`.
Choose limits using site evidence. The grid grows as the product of the two
axis lengths and finer spacing alone cannot establish measurement precision.

[Dietze et al. (2019)](https://doi.org/10.1029/2019WR026072) included a separate
zero-transport sample alongside random draws. The [authors’ supplementary
code](https://osf.io/5uzpw/) shows the two groups. This grid is a Python
extension. Include zero explicitly to evaluate that case at every depth.

## Run a fluvial inversion

The example uses 1,024 synthetic samples and five fixed candidates. Paste each
block in order into a Python script. For field data, read and calibrate the
waveforms upstream and supply regularly spaced samples and their actual rate.

### Compute and clip the observed spectrogram

```python
import numpy as np
from fluvialseis import clip_eseis_spectrogram, eseis_spectrogram

fs = 256
t = np.arange(1024) / fs
samples = 1e-6 * (
    np.sin(2 * np.pi * 32 * t)
    + 0.7 * np.cos(2 * np.pi * (12 * t + 2 * t**2))
    + 0.35 * np.sin(2 * np.pi * 87.3 * t)
    + 0.2 * np.cos(2 * np.pi * (65 * t - 5 * t**2))
)
raw = eseis_spectrogram(samples, sample_rate_hz=fs, window_seconds=1, overlap=0)
observed = clip_eseis_spectrogram(raw, frequency_range_hz=(5, 120), resolution=100)
assert observed.power_db.shape == (3, 100)
assert observed.start_samples.tolist() == [0, 256, 512]
```

Rows are time windows and columns are frequency labels. The R indexing rule
omits a window that would end on the last sample. The clip interpolates in dB
using the Forsythe–Malcolm–Moler cubic spline. Its end cubics extrapolate, so
choose a band within the observed frequency range. Python marks windows that
contain nonfinite samples as invalid.

### Build the reference catalogue

```python
from fluvialseis import ModelCandidate, build_catalogue

site = dict(
    d_s=0.07,
    s_s=0.5,
    r_s=2650,
    w_w=11,
    a_w=0.1,
    r_0=14,
    f_0=1,
    q_0=20,
    v_0=1200,
    p_0=0.48,
    n_0_a=0.8,
    n_0_b=1.0,
    e_0=0.17,
)
catalogue = build_catalogue(
    observed.frequency_hz,
    candidates=[
        ModelCandidate("A", 0.2, 0),
        ModelCandidate("B", 0.2, 2.5 / 2650),
        ModelCandidate("C", 1.2, 0),
        ModelCandidate("D", 1.2, 2.5 / 2650),
        ModelCandidate("E", 1.2, 5 / 2650),
    ],
    **site,
)
assert catalogue.combined_db.shape == (5, 100)
```

Each row specifies an ID, water depth `h_w` in metres, and volumetric
bedload flux `q_s` per unit width in m²/s. The example uses a median grain
diameter `d_s` of 0.07 m, a dimensionless spread `s_s` in natural-log
diameter, sediment density `r_s` in kg/m³, channel width `w_w` in metres,
and slope angle `a_w` in radians. The default turbulence formulation
requires depth greater than half the roughness length, `1.5 * d_s`.

Set `r_0` to the source-to-station distance in metres. The reference
frequency `f_0` is in Hz, the reference phase velocity `v_0` in m/s, and
the quality factor `q_0`, dispersion exponent `p_0` and quality-factor
exponent `e_0` are dimensionless. The catalogue uses both Green's function coefficients
and a fixed quality factor exponent of zero for turbulence. It uses `n_0_a`
and the supplied `e_0` for bedload, following the R catalogue path. The
models produce separate linear velocity powers, add them, then convert the sum
to dB. [Gimbert et al., turbulence](https://doi.org/10.1002/2014JF003201) ·
[Tsai et al., bedload](https://doi.org/10.1029/2011GL050255) ·
[Dietze et al., fluvial model inversion](https://doi.org/10.1029/2019WR026072)

### Match the windows

```python
from fluvialseis import fit_eseis

result = fit_eseis(observed, catalogue)
assert result.fit.candidate_ids == ("A", "A", "A")
print(np.round(result.fit.rmse_db, 2))  # [17.8  19.84 21.52]
for time, candidate in zip(result.time_seconds, result.selected_candidates, strict=True):
    if candidate is not None:
        print(time, candidate.h_w, candidate.q_s)  # seconds, m, m²/s
```

Build the catalogue on `observed.frequency_hz`. The labels must match exactly
in order. `fit_eseis` compares the labelled dB columns without interpolation
or unit conversion. It preserves `start_samples`, `time_seconds` and
`frequency_hz`. Windows marked invalid or containing nonfinite power keep
their place with `None` and NaN diagnostics. A candidate with zero flux is
a valid match.

Read the diagnostics from `result.fit`. `rmse_db` is the minimum unweighted
root mean square error in dB per window. `residual_db` gives the absolute
difference at each frequency for the winning row. `margin_db` gives the score
gap to the runner-up. A zero gap means an exact tie and the first row wins.
A single candidate gives an infinite margin. This gap measures score
separation and cannot establish statistical confidence.

If you already have aligned dB arrays, `fit_eseis_catalogue` remains available.
Check the frequency labels and apply any validity mask yourself before
passing arrays.

A winning row describes relative spectral fit within the specified
catalogue. The example has no ground-truth depth or flux. Physical inference
requires calibrated velocity, a justified normalization and site parameters,
and validation against independent observations.

### Inspect a window and its search limits

The five rows above omit one depth–flux pair. Build a complete rectangle to
compare every combination. This example uses the same site and observations.

```python
from fluvialseis import boundary_diagnostics, candidate_grid, rmse_surface

rows = candidate_grid(h_w=[1.2, 0.8, 0.5, 0.2], q_s=np.array([0, 0.5, 2.5, 5]) / 2650)
grid = build_catalogue(observed.frequency_hz, candidates=rows, **site)
fitted = fit_eseis(observed, grid)
surface = rmse_surface(observed, grid, window=0)
assert surface.rmse_db.shape == (4, 4)
assert surface.selected_candidate == fitted.selected_candidates[0]
assert surface.rmse_db.min() == fitted.fit.rmse_db[0]

limits = boundary_diagnostics(fitted)
print(limits.depth_upper, limits.flux_upper, limits.zero_flux)
```

Window indices start at zero. Read cell `[i, j]` at `depth_m[i]` and
`flux_m2_s[j]` on the returned surface. `candidate_ids` uses the same layout.
Axes follow first occurrence in the catalogue. For ties, use
`selected_candidate` because the first catalogue row can differ from the
first minimum in the displayed matrix. Invalid windows retain their time and
sample labels with NaN scores and no winner.

The fitter retains ordered candidate records. You can pass the original
catalogue as a second argument to check its rows and frequency labels.
Use `limits.valid` to exclude missing windows. The lower and upper flags
compare the selected row against numerical extrema. Fixed axes have a single
value and neither flag. `zero_flux` also applies to fixed zero flux.
`tied` marks an exact tie and the flags describe only the first winner.

An edge can reflect zero transport or a restricted search. An interior
winner can still miss a value between grid points. Examine the scores and
site evidence before adjusting limits. Neither diagnostic assigns confidence
or changes the fit. Use ordinary fitting for incomplete or duplicated grids.

## What matches R

| R workflow operation | Python equivalent | Comparison scope |
| --- | --- | --- |
| `signal_spectrum` | `eseis_spectrum` | Default periodogram, running mean and linear/log frequency-grid resampling. Near-zero roundoff from the R running mean can differ. |
| `signal_spectrogram` | `eseis_spectrogram` | Serial periodogram and Welch subwindows, overlap, alignment and historical frequency labels on finite traces. Python masks missing-sample windows. |
| Notebook `aux_clipspectrogram` | `clip_eseis_spectrogram`, `band_mean_db` | FMM interpolation in dB or the inclusive band mean for `res=1`. |
| `model_turbulence`, `model_bedload` | Same function names | Separate model powers on a common grid with the supported parametric grain-size distribution. |
| `fmi_parameters`, `fmi_spectra` | `sample_candidates`, `ModelCandidate`, `build_catalogue` | Explicit ordered rows, component mapping and linear power addition before dB. |
| `fmi_inversion` | `fit_eseis` or `fit_eseis_catalogue` | Unweighted dB scoring and first-row tie rule. R's `rmse` matrix corresponds to Python's per-bin `residual_db`. |

The R comparison excludes R's random number generator, autoregressive
spectra, waveform response removal, empirical grain-size
distributions and other environmental-seismology workflows. [eseis 0.8.1
manual and source](https://cran.r-project.org/package=eseis)

## Tests and reference results

To run the package tests from the checkout:

```sh
python -m pip install ".[test,miniseed]"
python -m pytest
```

The 0.1.0a3 synthetic comparison used 1,801 seconds at 350 Hz. Python and
R matched all 19 Welch window starts and all three 600-second starts.
The maximum Welch difference was 5.69 × 10⁻¹⁴ dB. Across 1,000 shared model
rows and 100 frequencies from 5 to 120 Hz, the maximum power difference
was 9.59 × 10⁻⁸ dB. Both implementations selected the same rows in all
three windows and recovered three known model spectra. The MiniSEED tests
use synthetic waveforms and responses. Field calibration remains unverified.

### Earlier 0.1.0a2 benchmark

The 67 tests covered analytic native PSDs, legacy spectra and interpolation,
gap and clock handling, component models, candidate ordering and inversion.
The wheel and source distribution passed the suite on macOS arm64 with
CPython 3.12, 3.13 and 3.14.

The numerical benchmark used the pinned eseis 0.8.1 functions under R 4.5.2
and the notebook's clipping helper. Two R runs produced 23 byte-identical
reference tables. The comparison checked frequency axes and window starts
first, then spectra, separate component powers, scores and selected IDs.

| Synthetic comparison | Measured maximum difference |
| --- | ---: |
| Raw spectrogram | 5.78 × 10⁻¹¹ dB |
| Spectrogram after clipping to 5–120 Hz | 2.65 × 10⁻¹¹ dB |
| Combined model spectra | 2.10 × 10⁻⁷ dB |
| Catalogue scores with identical R inputs | 7.11 × 10⁻¹⁵ dB |
| Winning scores with independently computed inputs | 6.38 × 10⁻⁸ dB |

All three coupled windows chose row A, and the R score margins to the
runner-up exceeded 22 dB. The shared-array tests also exercised an exact tie,
nearly equal scores and a missing window. These results apply to the pinned
workflow and the tested inputs.
