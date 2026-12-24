# Changelog

## Unreleased changes after 0.1.0a5

- Add `rmse_surface` for one window and `boundary_diagnostics` for fitted
  windows on complete depth and flux grids.
- Add `candidate_grid` to pair every supplied depth with every supplied flux
  in order, including explicit zero-flux cases.
- Match an `EseisSpectrogram` to a `ModelCatalogue` with `fit_eseis`.
  The returned `EseisFitResult` keeps window labels, selected candidates and
  diagnostics. The fitter checks frequency alignment and honors validity masks.

## 0.1.0a5 (unreleased)

- Estimate velocity power density from resampled instrument output with
  `read_resampled_velocity_psd`. Declare the native rate, original response
  and ObsPy Hann resampling explicitly. The historical eseis calculations
  and the native-rate MiniSEED reader retain their existing behavior.

## 0.1.0a4 (unreleased)

- Read a single MiniSEED file, ZIP or folder as time-ordered segments.
  Skip byte-identical duplicates, split gaps and reject overlaps.
- Apply instrument response removal once per contiguous segment when
  the input contains counts and the response covers the entire segment.

## 0.1.0a3 (unreleased)

- Average overlapping periodograms in linear power for the eseis Welch workflow.
- Summarize a frequency band as the mean of its dB values.
- Draw repeatable catalogues from depth and volumetric flux ranges.
- Read one continuous MiniSEED trace with the optional ObsPy dependency.
  Require declared velocity units or a matching response and prefilter for counts.

## 0.1.0a2

- Reproduce the scoped eseis 0.8.1 default periodogram, spectrogram and
  fluvial-workflow interpolation in Python.
- Compute turbulence and bedload powers and build an ordered fluvial catalogue.
- Match aligned dB spectra using the eseis scoring rule and report score
  margins and absolute per-frequency residuals.
- Update project URLs to PyEnvSeis.

## 0.1.0a1

- Estimate one-sided velocity power spectra and windowed PSDs.
- Preserve waveform gaps and interpolate within the observed frequency band.
- Match observed PSDs to a caller-supplied catalogue and report fit errors in dB.
