"""Run with python docs/example.py after installing this checkout.

Regenerate the static guide's synthetic spectra and search results. No station
data or browser-side fitting is involved. Flux inputs below are kg/(m s).
"""

import json
from pathlib import Path

import numpy as np

from fluvialseis import (
    EseisSpectrogram,
    ModelCandidate,
    boundary_diagnostics,
    build_catalogue,
    candidate_grid,
    fit_eseis,
    rmse_surface,
)

FREQUENCY = np.linspace(5, 120, 100)
SITE = {
    "d_s": 0.07,
    "s_s": 0.5,
    "r_s": 2650,
    "w_w": 11,
    "a_w": 0.1,
    "r_0": 14,
    "f_0": 1,
    "q_0": 20,
    "v_0": 1200,
    "p_0": 0.48,
    "n_0_a": 0.8,
    "n_0_b": 1,
    "e_0": 0.17,
}
TARGETS = [(0.5, 0), (0.8, 2.5), (0.65, 1.25), (1.7, 7)]
GRIDS = [
    ([1.2, 0.8, 0.5, 0.2], [0, 0.5, 2.5, 5]),
    ([2, 1.7, 1.2, 0.8, 0.5, 0.2], [0, 0.5, 2.5, 5, 7, 9]),
]


def experiment():
    rows = [ModelCandidate(str(i), h, q / SITE["r_s"]) for i, (h, q) in enumerate(TARGETS)]
    target = build_catalogue(FREQUENCY, candidates=rows, **SITE)
    # These four labels index separate controls, not elapsed field time.
    observed = EseisSpectrogram(
        FREQUENCY, np.arange(4), np.arange(4.0), target.combined_db, np.ones(4, dtype=bool)
    )
    curves = {
        name: (10 * np.log10(power[1])).round(4).tolist()
        for name, power in [
            ("water", target.turbulence_power),
            ("bed", target.bedload_power),
            ("total", target.combined_power),
        ]
    }
    grids = []
    for depths, fluxes in GRIDS:
        candidates = candidate_grid(h_w=depths, q_s=np.array(fluxes) / SITE["r_s"])
        catalogue = build_catalogue(FREQUENCY, candidates=candidates, **SITE)
        result = fit_eseis(observed, catalogue)
        flags = boundary_diagnostics(result)
        cases = []
        for i in range(len(rows)):
            surface = rmse_surface(observed, catalogue, window=i)
            assert surface.selected_candidate == result.selected_candidates[i]
            winner = np.argwhere(surface.candidate_ids == result.fit.candidate_ids[i])[0]
            cases.append(
                {
                    "scores": surface.rmse_db.round(6).tolist(),
                    "winner": winner.tolist(),
                    "flags": [
                        key
                        for key in (
                            "zero_flux",
                            "flux_lower",
                            "flux_upper",
                            "depth_lower",
                            "depth_upper",
                        )
                        if getattr(flags, key)[i]
                    ],
                }
            )
        grids.append({"depths": depths, "fluxes": fluxes, "cases": cases})
    return {
        "curves": curves,
        "frequency": FREQUENCY.round(6).tolist(),
        "targets": TARGETS,
        "grids": grids,
    }


if __name__ == "__main__":
    data = experiment()
    output = Path(__file__).parent / "assets" / "experiment.js"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        "const experiment = " + json.dumps(data, allow_nan=False) + ";\n", encoding="utf-8"
    )
    print(output)
