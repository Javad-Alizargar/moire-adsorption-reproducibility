"""Independently verify the enlarged cosine-basis benchmark summaries and solver."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from adsorption_inverse_benchmark import (  # noqa: E402
    CALIBRATION, CASES, D_LIMITS, NOISE, SPATIAL_GAIN, TIMES, exact_operator,
    fv_operator, observe, profile_linear,
)


def check_basis():
    """Project the periodic physical stencil to the retained cosine basis."""
    highest_error = 0.0
    full_grid_difference = 0.0
    for case in CASES:
        for n in [12, 24, 48]:
            step = case['side'] / n
            lattice = np.arange(n)
            modes = np.arange(n // 2)
            basis = np.cos(2 * np.pi * np.outer(lattice, modes) / n)
            basis[:, 0] /= np.sqrt(n)
            basis[:, 1:] *= np.sqrt(2 / n)

            unit = np.eye(n)
            four_face_laplacian = (4 / (3 * step**2)) * (
                np.roll(unit, 1, axis=0) + np.roll(unit, -1, axis=0) - 2 * unit
            )
            physical = (-case['D'] * four_face_laplacian
                        + np.diag(case['b'] * (1 + case['delta'] * np.cos(2 * np.pi * lattice / n))))
            decays = 8 * (1 - np.cos(2 * np.pi * modes / n)) / (3 * step**2)
            diagonal = case['b'] + case['D'] * decays
            adjacent = np.full(n // 2 - 1, case['b'] * case['delta'] / 2)
            adjacent[0] *= np.sqrt(2)
            target = np.diag(diagonal) + np.diag(adjacent, k=1) + np.diag(adjacent, k=-1)
            difference = np.max(np.abs(basis.T @ physical @ basis - target))
            highest_error = max(highest_error, difference)

            # Heterogeneous exchange can couple to the omitted Nyquist cosine.
            # Its treatment must converge with resolution, rather than claiming
            # the truncated and full physical grids are algebraically identical.
            boundary = np.cos(np.pi * lattice) / np.sqrt(n)
            full_grid_difference = max(full_grid_difference, abs(boundary @ physical @ basis[:, -1]))

    assert highest_error < 2e-11
    return {'maximum_basis_projection_difference': highest_error,
            'maximum_truncated_Nyquist_coupling_coefficient': full_grid_difference}


def check_active_set():
    """Compare fitted predictions with an independent Lawson-Hanson NNLS solve."""
    mask = np.arange(len(TIMES)) % 2 == 1
    rng = np.random.default_rng(81992)
    max_difference = 0.0
    compared = 0
    for ci, case in enumerate(CASES):
        for width in [0.10, 0.20, 0.35]:
            mean, excess = exact_operator(case, width, TIMES, CALIBRATION)
            truth = observe(mean, excess, mask, SPATIAL_GAIN)
            for d in [D_LIMITS[0], case['D'], D_LIMITS[1]]:
                m, z = fv_operator(case['side'], d, case['b'], case['delta'], width, TIMES, CALIBRATION)
                design = np.column_stack((m, mask * z))
                for error in rng.normal(0, NOISE, (10, TIMES.size)):
                    actual, _ = profile_linear(m, z, mask, truth + error)
                    independent, _ = nnls(design, truth + error)
                    max_difference = max(max_difference, np.max(np.abs(actual - design @ independent)))
                    compared += 1
    assert max_difference < 1e-12
    return {'profiles_compared_to_SciPy_nnls': compared, 'maximum_prediction_difference': max_difference}


def check_summaries(record):
    repeats = record['design']['random_replicates']
    assert repeats == 192
    for row, summary in zip(record['runs'], record['summary']):
        assert len(row['fits']) == repeats
        fits = [fit for fit in row['fits'] if fit['D_fit'] is not None]
        if not fits:
            assert row['design'] == 'mean' and row['case']['delta'] == 0
            assert summary['D_search_bound_hit_fraction'] is None
            continue
        true_d = row['case']['D']
        recovered = np.array([fit['D_fit'] for fit in fits])
        error = abs((recovered - true_d) / true_d)
        qs = np.percentile(error, [25, 50, 75])
        assert np.allclose(qs[[0, 2]], summary['absolute_relative_D_error_iqr'], atol=1e-14)
        assert np.isclose(qs[1], summary['median_absolute_relative_D_error'], atol=1e-14)
        threshold = record['design']['D_bound_natural_log_tolerance']
        near_lo = recovered <= D_LIMITS[0] * np.exp(threshold)
        near_hi = recovered >= D_LIMITS[1] * np.exp(-threshold)
        assert int(np.sum(near_lo | near_hi)) == summary['D_search_bound_hits']
        assert np.mean(near_lo | near_hi) == summary['D_search_bound_hit_fraction']

    return {'cases_times_widths_times_designs': len(record['runs']), 'repeats_per_cell': repeats,
            'fits_including_structural_mean_null': len(record['runs']) * repeats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', type=Path, help='optional v1.0.0 24-draw result JSON')
    args = parser.parse_args()
    source = PROJECT / 'results' / 'adsorption_inverse_benchmark.json'
    raw = source.read_bytes()
    record = json.loads(raw)
    audit = {'result_sha256': hashlib.sha256(raw).hexdigest(), **check_basis(), **check_active_set(),
             **check_summaries(record)}
    if args.legacy:
        legacy = json.loads(args.legacy.read_bytes())
        original = legacy['design']['random_replicates']
        for current, old in zip(record['runs'], legacy['runs']):
            assert current['fits'][:original] == old['fits']
            assert current['expected_data_profile'] == old['expected_data_profile']
            assert current['first_trial_profile'] == old['first_trial_profile']
        audit['exactly_preserved_original_fits'] = original * len(legacy['runs'])
        audit['exactly_preserved_original_profiles'] = 2 * len(legacy['runs'])
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
