# PyEnvSeis — Fluvial seismology in Python

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-dark.png">
  <img src="docs/assets/readme-light.png" width="1440" alt="PyEnvSeis. A synthetic ground velocity spectrum peaks at 32 Hz.">
</picture>

Calculate seismic power spectra, model river turbulence and bedload transport,
and compare observations with candidate water depths and sediment fluxes.
PyEnvSeis runs in Python with NumPy and SciPy. The package and import name
are **`fluvialseis`**.

[Install](#install) · [Quick start](#quick-start) · [Interactive examples](https://sardorsob.github.io/PyEnvSeis/) · [User guide](GUIDE.md) · [Changes](CHANGELOG.md) · [Cite](#citation-and-license)

## Install

Use CPython 3.12–3.14 in a [virtual environment](GUIDE.md#install).
Install this research preview from source.

```sh
git clone https://github.com/sardorsob/PyEnvSeis.git
cd PyEnvSeis
python -m pip install .
```

For MiniSEED files, folders and ZIP archives, install the optional ObsPy
reader with `python -m pip install ".[miniseed]"` from the checkout.

## Quick start

Find the strongest frequency in four seconds of synthetic ground velocity.

```python
import numpy as np
from fluvialseis import periodogram

fs = 256
t = np.arange(4 * fs) / fs
velocity = 2e-6 * np.sin(2 * np.pi * 32 * t)
psd = periodogram(velocity, sample_rate_hz=fs, window="boxcar", detrend=False)

peak = psd.frequency_hz[np.argmax(psd.power)]
print(f"Peak: {peak:g} Hz")
```

Expect **`Peak: 32 Hz`**. The banner uses a more complex
[synthetic signal](GUIDE.md#compute-and-clip-the-observed-spectrogram)
with the same dominant frequency.

## Choose a workflow

| Task | Start here |
| --- | --- |
| Read a recording and check its units | [MiniSEED and instrument response](GUIDE.md#read-a-miniseed-recording) |
| Compare calibrated velocity spectra across time | [Windowing, gaps and matching](GUIDE.md#compare-a-series-of-spectra) |
| Average overlapping spectra | [Welch subwindows and band summaries](GUIDE.md#compare-short-and-long-windows) |
| Model river noise and fit depth and flux | [Worked fluvial inversion](GUIDE.md#run-a-fluvial-inversion) |
| Check competing solutions and grid limits | [RMSE surfaces and boundary flags](GUIDE.md#inspect-a-window-and-its-search-limits) |

[Explore the inversion grid](https://sardorsob.github.io/PyEnvSeis/#inversion)
to see when a wider grid improves the fit. For offline use, open
`docs/index.html` from your checkout.
[Reproduce the figures with the tested Python example](https://github.com/sardorsob/PyEnvSeis/blob/275343ca2dc98877d38cabb1eb82b1215ee0bd6a/docs/example.py).

## What matches R?

PyEnvSeis reproduces [selected calculations from R eseis 0.8.1](GUIDE.md#what-matches-r)
without requiring R. The historical spectrum convention differs from the
one-sided velocity power spectral density in the quick start. Check
[units and normalization](GUIDE.md#choose-the-spectrum-convention) before
comparing spectra.

A winning model is the closest match among the candidates you supplied.
Interpreting it as a field measurement requires calibration, site-specific
parameters and independent observations. See the [reference tests and limits](GUIDE.md#tests-and-reference-results).

## Development

```sh
python -m pip install ".[test,miniseed]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy
```

Build a wheel and source distribution with `python -m build` after installing
the `build` frontend. GitHub Actions is configured to test pip installs across
three Python versions on Linux, macOS, and Windows.

## Citation and license

PyEnvSeis reproduces a fluvial workflow from the R package **eseis**, the Environmental
Seismology Toolbox developed by Michael Dietze and contributors Christoph
Burow, Sophie Lagarde, and Clément Hibert. The catalogue-matching workflow is
informed by the fluvial model inversion method of Dietze and colleagues.
[eseis package](https://cran.r-project.org/package=eseis) ·
[Dietze 2018](https://doi.org/10.5194/esurf-6-669-2018) ·
[Dietze et al. 2019](https://doi.org/10.1029/2019WR026072) ·
[Gimbert et al. 2014, turbulence](https://doi.org/10.1002/2014JF003201) ·
[Tsai et al. 2012, bedload](https://doi.org/10.1029/2011GL050255)

See [CITATION.cff](CITATION.cff) for citation metadata. PyEnvSeis's original
Python implementation and documentation are available under the [MIT License](LICENSE).
The referenced eseis software is distributed separately under GPL-3.
