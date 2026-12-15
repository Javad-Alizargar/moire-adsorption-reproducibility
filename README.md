# Spatial-resolution limits for inferring lateral diffusion from moiré adsorption transients

Version 1.1.0 of the reproduction files for Javad Alizargar's research paper. The benchmark compares three stripe cases, adds spatially varying desorption on a sixfold two-dimensional surface, and tests a synthetic inverse model driven by an archived dosing pressure history. The experimental replay estimates kinetics from cryogenic water on supported monolayer graphene.

## Run the analyses

With Python 3.10 and the pinned packages in requirements.txt, run from the repository root:

```text
python -m pip install -r requirements.txt
python periodic_coverage_pilot.py
python adsorption_inverse_benchmark.py
python moire_2d_inverse_benchmark.py
python data/upstream/cambridge-55076/replay_water_kinetics.py
python archive_pressure_benchmark.py
python manuscript/scripts/verify_analytical_limits.py
python verification/verify_revised_ensemble.py
python -c "import runpy; runpy.run_path('manuscript/scripts/build_manuscript_inputs.py')['write_numbers']()"
python manuscript/scripts/plot_physical_figures.py
python manuscript/scripts/plot_inverse_figures.py
python manuscript/scripts/plot_moire_2d.py
python manuscript/scripts/plot_archive_pressure_figure.py
python manuscript/scripts/plot_experimental_figures.py
```

The Cambridge archive is included and verified by the replay code. No network is needed after installing dependencies. The verification used one BLAS thread for the revised 2D and archive-pressure studies. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 before starting Python to repeat that environment.

## Inputs and expected results

| Output | Reproduction record |
| --- | --- |
| Stripe inference, 192 paired noise draws per case | `results/adsorption_inverse_benchmark.json` |
| Two-dimensional sixfold inference, 200 paired noise draws | `results/moire_2d_inverse_benchmark.json` |
| Archive pressure challenge, 128 paired noise draws per arm | `results/archive_pressure_benchmark.json` |
| Lattice and analytical controls | `results/periodic_coverage_pilot.json`, `results/manuscript_analytical_audit.json` |
| Main figures and two detailed experimental replay figures | `manuscript/figures/*.pdf` |
| Source hashes and figure computations | `manuscript/*-figure-evidence.json` |
| Numerical table and manuscript inputs | `manuscript/synthetic_table.tex`, `manuscript/replay_table.tex`, `manuscript/result_macros.tex` |
| Archived kinetic replay and 5,167 transformed dosing measurements | `data/upstream/cambridge-55076/` |

The archive-pressure comparison uses the same dimensionless solver as the stripe benchmark. It uses a normalized pressure history and keeps the original pulse and an equal-dose pulse as comparators. The archived specular reflectivity and spin-echo values are separate measurements and do not enter the synthetic inverse fit. The kinetic replay recovers 59.70 and 60.18 meV under archived weighting and leveling.

The `write_numbers` entry point reproduces the two generated result tables and numerical manuscript macros. Table 1 settings are in `CASES` in the stripe code and are recorded with the corresponding synthetic runs. The detailed replay plots retain file names `fig5-echo-replay.pdf` and `fig6-dosing-replay.pdf`; the revised manuscript uses the sixfold and integrated archive plots in those positions.

`SHA256SUMS` records delivered file bytes. Regenerated vector PDFs can contain different timestamp metadata despite identical graphics. Numerical output digits can vary with platform and linear-algebra implementation.

## Attribution and licensing

The original study code is available under the [MIT License](LICENSE). The Cambridge archive and the derived Cambridge data are [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), subject to any contrary notices on the original material. The Cambridge archive is unchanged. The replay estimates rate and activation-energy fits and converts dosing time, pressure and reflectivity to the displayed quantities. The archive-pressure figure and detailed replay figures replot and analyze the Cambridge data.

> Tamtögl, A., Bahn, E., Sacchi, M., et al. (2021). *Data supporting Motion of water monomers reveals a kinetic barrier to ice nucleation on graphene*. Apollo, University of Cambridge. [10.17863/CAM.55076](https://doi.org/10.17863/CAM.55076).

The accompanying article is [Tamtögl et al., Nature Communications 12, 3120 (2021)](https://doi.org/10.1038/s41467-021-23226-5). The source record, original file checksums and transformations are documented in [`provenance.json`](data/upstream/cambridge-55076/provenance.json).
