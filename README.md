# Spatial-resolution limits for inferring lateral diffusion from moiré adsorption transients

Reproduction files for the study by Javad Alizargar. The three synthetic cases examine how the spatial footprint of a measurement changes the recovery of a diffusion coefficient. The separate experimental replay uses cryogenic water on supported monolayer graphene, with results reported independently of the synthetic inverse benchmark.

## Run the analyses

The package was checked with Python 3.10.6 using the pinned packages in `requirements.txt`. Run these commands from the root directory. The Cambridge archive is included and the replay script verifies its SHA-256 before reading it. No network access is required after installing the dependencies.

```text
python -m pip install -r requirements.txt
python periodic_coverage_pilot.py
python adsorption_inverse_benchmark.py
python data/upstream/cambridge-55076/replay_water_kinetics.py
python manuscript/scripts/verify_analytical_limits.py
python -c "import runpy; runpy.run_path('manuscript/scripts/build_manuscript_inputs.py')['write_numbers']()"
python manuscript/scripts/plot_physical_figures.py
python manuscript/scripts/plot_inverse_figures.py
python manuscript/scripts/plot_experimental_figures.py
```

The `write_numbers` entry point generates the two result tables and the numbers displayed in the text. Numerical entries in the first table come from `CASES` in `adsorption_inverse_benchmark.py` and are also stored under `runs[].case` in `results/adsorption_inverse_benchmark.json`. The retained `manuscript/` path matches the scripts' output conventions and contains their inputs, evidence and graphics.

## Inputs and expected results

| Output | Reproduction record |
| --- | --- |
| Conservative lattice pilot, inverse trials, profiles and analytical checks | `results/*.json` |
| Six vector figures | `manuscript/figures/*.pdf` |
| Figure inputs, computations and source hashes | `manuscript/*-figure-evidence.json` |
| Inverse and experimental result tables with manuscript numerical macros | `manuscript/synthetic_table.tex`, `manuscript/replay_table.tex`, `manuscript/result_macros.tex` |
| Experimental replay fits and transformed dosing series | `data/upstream/cambridge-55076/water_kinetics_replay.json`, `data/upstream/cambridge-55076/uptake_reflectivity_replay.csv` |

The inverse records include 24 paired Gaussian-noise draws per case and design setting, seeded in the source. A different pressure waveform is reserved for the forecast test. The Cambridge replay recovers two activation energies of 59.70 and 60.18 meV under the archived half-width weighting and tail treatment. Its dosing output contains 5,167 rows across five traces.

The archive's `SHA256SUMS` records delivered file bytes. Rerendered vector PDFs can carry different PDF metadata even when the drawings and text are identical. Small optimizer differences across numerical platforms can affect saved floating-point digits.

## Attribution and licensing

The original study code is available under the [MIT License](LICENSE). The Cambridge archive and the derived Cambridge data are [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), subject to any contrary notices on the original material. The Cambridge archive is unchanged. The replay estimates rate and activation-energy fits and converts dosing time, pressure and reflectivity to the displayed quantities. Figures 5 and 6 replot and analyze the Cambridge data.

> Tamtögl, A., Bahn, E., Sacchi, M., et al. (2021). *Data supporting Motion of water monomers reveals a kinetic barrier to ice nucleation on graphene*. Apollo, University of Cambridge. [10.17863/CAM.55076](https://doi.org/10.17863/CAM.55076).

The accompanying article is [Tamtögl et al., Nature Communications 12, 3120 (2021)](https://doi.org/10.1038/s41467-021-23226-5). The source record, original file checksums and transformations are documented in [`provenance.json`](data/upstream/cambridge-55076/provenance.json).
