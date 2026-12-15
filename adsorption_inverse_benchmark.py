"""Compare matched-budget synthetic uptake and registered surface measurements.

The model describes a dilute neutral adsorbate on an ideal rhombic cell. All
rates, lengths, observation errors and pressure inputs are nondimensional.
The prescribed spatial coefficients are illustrative. An independent FFT
discretization generates the observations used for the inverse benchmark.
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import least_squares, minimize_scalar


# Times and level changes for calibration and a completely withheld protocol.
CALIBRATION = [(0.0, 1.0), (1.4, -1.0), (2.5, 1.0), (3.2, -1.0)]
VALIDATION = [(0.0, 0.55), (0.60, 0.70), (2.2, -0.80), (3.1, -0.45)]
TIMES = np.linspace(0.06, 5.0, 32)
PREDICT_TIMES = np.linspace(0.0, 5.0, 101)
NOISE = 2e-4
SOURCE_AMPLITUDE = 0.018
SOURCE_CONTRAST = 0.65
SPATIAL_GAIN = 0.85
BLURS = [0.10, 0.20, 0.35]
D_LIMITS = (0.003, 0.20)
B_LIMITS = (0.40, 2.00)
REPEATS = 192
BOUND_LOG_TOLERANCE = 0.01
TRF_OPTIONS = dict(method='trf', jac='2-point', diff_step=None, tr_solver='exact',
                   ftol=1e-8, xtol=1e-8, gtol=1e-8, x_scale=1.0, loss='linear', max_nfev=55)
BOUNDED_OPTIONS = dict(xatol=1e-5, maxiter=500)
CASES = [
    {'name': 'uniform exchange', 'side': 1.0, 'D': 0.030, 'b': 1.0, 'delta': 0.0},
    {'name': 'small cell and weak heterogeneity', 'side': 0.8, 'D': 0.020, 'b': 0.85, 'delta': 0.10},
    {'name': 'large cell and stronger heterogeneity', 'side': 1.25, 'D': 0.045, 'b': 1.15, 'delta': 0.32},
]


def integrated_steps(rates, times, protocol):
    """Integrate piecewise constant forcing against exponential decays."""
    event_times, jumps = np.asarray(protocol).T
    elapsed = np.maximum(times[:, None] - event_times, 0.0)
    kernel = -np.expm1(-elapsed[..., None] * rates) / rates
    return np.einsum('tem,e->tm', kernel, jumps)


def exact_operator(case, blur, times, protocol, points=96, second_harmonic=0.0):
    """Independent Fourier collocation in the physical grid representation."""
    u = np.arange(points) / points
    mode = np.cos(2.0 * np.pi * u)
    indices = np.fft.fftfreq(points, d=1.0 / points)
    q = (4.0 * np.pi / (np.sqrt(3.0) * case['side'])) * indices
    negative_laplacian = np.fft.ifft(q**2 * np.fft.fft(np.eye(points), axis=1), axis=1).real
    b = case['b'] * (1.0 + case['delta'] * mode + second_harmonic * np.cos(4.0 * np.pi * u))
    decay = case['D'] * negative_laplacian + np.diag(b)
    rates, vectors = eigh(decay)
    source = 1.0 + SOURCE_CONTRAST * mode
    field = (integrated_steps(rates, times, protocol) * (vectors.T @ source)) @ vectors.T
    mean = field.mean(axis=1)
    weights = np.fft.ifft(np.exp(-0.5 * (q * blur * case['side'])**2)).real
    # Unit transfer at q=0 preserves uniform sensor input on the periodic grid.
    assert np.isclose(weights.sum(), 1.0, rtol=0.0, atol=2e-14)
    return mean, field @ weights - mean


def fv_operator(side, diffusivity, b, delta, blur, times, protocol, points=24):
    """Coarse periodic FV diffusion in an even cosine basis.

    Because the input and coefficients depend only on fractional coordinate u,
    the six-neighbor hexagonal-dual stencil reduces to a cyclic second
    difference with coefficient 4/(3h^2). The fit uses points/2 modes,
    indexed from 0 to points/2-1, excluding the Nyquist mode.
    """
    indices = np.arange(points // 2)
    h = side / points
    wave_decays = 8.0 * (1.0 - np.cos(2.0 * np.pi * indices / points)) / (3.0 * h**2)
    diagonal = b + diffusivity * wave_decays
    off_diagonal = np.full(len(indices) - 1, b * delta / 2.0)
    off_diagonal[0] = b * delta / np.sqrt(2.0)
    rates, vectors = eigh_tridiagonal(diagonal, off_diagonal)
    source = np.zeros(len(indices))
    source[:2] = [1.0, SOURCE_CONTRAST / np.sqrt(2.0)]
    coefficients = (integrated_steps(rates, times, protocol) * (vectors.T @ source)) @ vectors.T
    q = (4.0 * np.pi / (np.sqrt(3.0) * side)) * indices[1:]
    spatial_response = np.sqrt(2.0) * np.exp(-0.5 * (q * blur * side)**2)
    return coefficients[:, 0], coefficients[:, 1:] @ spatial_response


def observe(mean, contrast, local_mask, gain):
    return SOURCE_AMPLITUDE * (mean + gain * local_mask * contrast)


def profile_linear(mean, contrast, local_mask, observed):
    if not np.any(local_mask):
        amplitude = max(0.0, np.dot(mean, observed) / np.dot(mean, mean))
        return mean * amplitude, (float(amplitude), None)
    design = np.column_stack([mean, local_mask * contrast])
    weights, _, _, _ = np.linalg.lstsq(design, observed, rcond=None)
    # Match a nonnegative adsorption amplitude and nonnegative excess response
    # calibration, including the two boundary solutions if required.
    if np.any(weights < 0.0):
        column_weights = np.maximum(0.0, (design.T @ observed) / np.sum(design**2, axis=0))
        candidates = np.diag(column_weights)
        errors = np.sum((design @ candidates - observed[:, None])**2, axis=0)
        weights = candidates[:, np.argmin(errors)]
    return design @ weights, tuple(map(float, weights))


def inverse_problem(case, blur, mask, observed, points=24, gain=SPATIAL_GAIN):
    few_parameters = case['delta'] == 0.0 and not np.any(mask)

    def residual(parameters, return_params=False):
        diffusivity, b = np.exp(parameters)
        mean, contrast = fv_operator(case['side'], diffusivity, b, case['delta'], blur,
                                     TIMES, CALIBRATION, points=points)
        prediction, weights = profile_linear(mean, contrast, mask, observed)
        if return_params:
            return weights
        return (prediction - observed) / NOISE

    if few_parameters:
        fit = minimize_scalar(lambda log_b: np.sum(residual([np.log(D_LIMITS[0]), log_b])**2),
                              bounds=np.log(B_LIMITS), method='bounded', options=BOUNDED_OPTIONS)
        log_fit = [np.log(D_LIMITS[0]), fit.x]
        diffusivity = None
    else:
        bounds = np.log([[D_LIMITS[0], B_LIMITS[0]], [D_LIMITS[1], B_LIMITS[1]]])
        starts = [(0.012, 1.0), (0.085, 1.0)]
        fits = [least_squares(residual, np.log(start), bounds=bounds, **TRF_OPTIONS) for start in starts]
        fit = min(fits, key=lambda item: item.cost)
        if not fit.success:
            raise RuntimeError(fit.message)
        log_fit = fit.x
        diffusivity = float(np.exp(log_fit[0]))
    b = float(np.exp(log_fit[1]))
    weights = residual(log_fit, return_params=True)
    prediction = None
    if diffusivity is not None:
        pred_mean, pred_contrast = fv_operator(case['side'], diffusivity, b, case['delta'], blur,
                                               PREDICT_TIMES, VALIDATION, points=points)
        # Keep the source amplitude and local gain separate. For mean-only
        # samples no spatial gain was estimated. Report its best-case error
        # using the known simulated gain, with that advantage explicitly tagged.
        beta = weights[1] if weights[1] is not None else weights[0] * gain
        prediction = weights[0] * pred_mean + beta * pred_contrast
    return {'D_fit': diffusivity, 'b_fit': b, 'amplitude_fit': weights[0],
            'contrast_amplitude_fit': weights[1], 'chi_square': float(np.sum(residual(log_fit)**2))}, prediction, residual


def profile_diffusion(residual):
    """Chi-square profile with exchange rate and amplitudes reoptimized."""
    rows = []
    for diffusivity in np.geomspace(*D_LIMITS, 61):
        def objective(log_b):
            values = residual([np.log(diffusivity), log_b])
            return np.dot(values, values)

        fit = minimize_scalar(objective, bounds=np.log(B_LIMITS), method='bounded', options=BOUNDED_OPTIONS)
        rows.append([float(diffusivity), float(fit.fun)])
    minimum = min(row[1] for row in rows)
    # Approximate likelihood contour for one profiled parameter, descriptive
    # in weakly identified/boundary regimes. Coverage is not asserted.
    within = [row[0] for row in rows if row[1] - minimum <= 3.84146]
    return {'points': [[d, cost - minimum] for d, cost in rows],
            'sampled_likelihood_set': [min(within), max(within)],
            'touches_search_bound': within[0] == D_LIMITS[0] or within[-1] == D_LIMITS[-1]}


def cases_to_run(repeats=REPEATS):
    designs = {'mean': np.zeros(len(TIMES), dtype=bool), 'mixed': np.arange(len(TIMES)) % 2 == 1}
    rows = []
    for ci, case in enumerate(CASES):
        # Use the same noise realization for each comparison at fixed case and
        # measurement time, including across sensor widths. Mean-only outcomes
        # are thereby invariant to an unused local observation width.
        rng = np.random.default_rng(8040 + 100 * ci)
        noise = rng.normal(0.0, NOISE, (repeats, len(TIMES)))
        for blur in BLURS:
            mean, contrast = exact_operator(case, blur, TIMES, CALIBRATION)
            v_mean, v_contrast = exact_operator(case, blur, PREDICT_TIMES, VALIDATION)
            validation_truth = SOURCE_AMPLITUDE * (v_mean + SPATIAL_GAIN * v_contrast)
            for name, mask in designs.items():
                noiseless = observe(mean, contrast, mask, SPATIAL_GAIN)
                row = {'case': case, 'blur_sigma_over_side': blur, 'design': name,
                       'observations': int(len(TIMES)), 'local_observations': int(mask.sum()),
                       'validation_gain': 'known (favorable to mean-only)' if name == 'mean' else 'estimated',
                       'fits': []}
                _, _, expected_residual = inverse_problem(case, blur, mask, noiseless)
                row['expected_data_profile'] = profile_diffusion(expected_residual)
                for trial, perturbation in enumerate(noise):
                    fitted, predicted, residual = inverse_problem(case, blur, mask, noiseless + perturbation)
                    if predicted is not None:
                        fitted['heldout_local_rmse'] = float(np.sqrt(np.mean((validation_truth - predicted)**2)))
                    if trial == 0:
                        row['first_trial_profile'] = profile_diffusion(residual)
                    row['fits'].append(fitted)
                rows.append(row)
    return rows


def verify_model():
    checks = {}
    for case in CASES:
        expected = exact_operator(case, 0.10, TIMES, CALIBRATION, points=96)
        refined = exact_operator(case, 0.10, TIMES, CALIBRATION, points=144)
        errors = []
        for points in (12, 24, 48):
            actual = fv_operator(case['side'], case['D'], case['b'], case['delta'],
                                 0.10, TIMES, CALIBRATION, points=points)
            errors.append(float(max(np.max(np.abs(f - s)) for f, s in zip(actual, refined))))
        assert max(np.max(np.abs(a - b)) for a, b in zip(expected, refined)) < 1e-9
        assert errors[1] < 0.28 * errors[0] and errors[2] < 0.28 * errors[1]
        checks[case['name']] = {'unscaled_max_trace_error_grid_12_24_48': errors}
    case = CASES[0]
    low = exact_operator({**case, 'D': D_LIMITS[0]}, 0.10, TIMES, CALIBRATION)[0]
    high = exact_operator({**case, 'D': D_LIMITS[1]}, 0.10, TIMES, CALIBRATION)[0]
    assert np.max(np.abs(low - high)) < 1e-10
    checks['noiseless_uniform_exchange_mean_max_difference'] = float(np.max(np.abs(low - high)))
    return checks


def verify_closed_form():
    case = CASES[0]
    rates = np.array([case['b'], case['b'] + case['D'] * 16.0 * np.pi**2 / (3.0 * case['side']**2)])
    exact_mean, exact_contrast = exact_operator(case, 0.10, TIMES, CALIBRATION)
    observed = integrated_steps(rates, TIMES, CALIBRATION)
    q2 = 16.0 * np.pi**2 / 3.0
    assert np.max(np.abs(exact_mean - observed[:, 0])) < 1e-10
    assert np.max(np.abs(exact_contrast - SOURCE_CONTRAST * np.exp(-0.5 * q2 * 0.10**2) * observed[:, 1])) < 1e-10


def discrepancy_check(repeats=REPEATS):
    """Keep the actual pressure schedule and add an unmodeled exchange mode."""
    case = CASES[-1]
    blur = 0.10
    mask = np.arange(len(TIMES)) % 2 == 1
    rng = np.random.default_rng(8240)
    noise = rng.normal(0.0, NOISE, (repeats, len(TIMES)))
    rows = []
    for perturbation in [0.0, 0.12, -0.12]:
        mean, contrast = exact_operator(case, blur, TIMES, CALIBRATION, second_harmonic=perturbation)
        v_mean, v_contrast = exact_operator(case, blur, PREDICT_TIMES, VALIDATION, second_harmonic=perturbation)
        observed = observe(mean, contrast, mask, SPATIAL_GAIN)
        truth = SOURCE_AMPLITUDE * (v_mean + SPATIAL_GAIN * v_contrast)
        estimates, rmse = [], []
        for error in noise:
            fit, forecast, _ = inverse_problem(case, blur, mask, observed + error)
            estimates.append(fit['D_fit'])
            rmse.append(np.sqrt(np.mean((forecast - truth)**2)))
        rows.append({'second_exchange_harmonic': perturbation,
                     'median_signed_relative_D_error': float(np.median(np.array(estimates) / case['D'] - 1.0)),
                     'median_absolute_relative_D_error': float(np.median(np.abs(np.array(estimates) / case['D'] - 1.0))),
                     'signed_relative_D_error_iqr': np.quantile(np.array(estimates) / case['D'] - 1.0, [0.25, 0.75]).tolist(),
                     'median_heldout_local_rmse': float(np.median(rmse)),
                     'heldout_local_rmse_iqr': np.quantile(rmse, [0.25, 0.75]).tolist()})
    return rows


def summarize(rows):
    summaries = []
    for row in rows:
        true_d = row['case']['D']
        recovered = np.array([fit['D_fit'] for fit in row['fits'] if fit['D_fit'] is not None])
        recovery_error = np.abs(recovered / true_d - 1)
        near_bound = np.any(np.abs(np.log(recovered[:, None] / D_LIMITS)) < BOUND_LOG_TOLERANCE, axis=1)
        validation = [fit['heldout_local_rmse'] for fit in row['fits'] if 'heldout_local_rmse' in fit]
        summaries.append({
            'case': row['case']['name'], 'blur': row['blur_sigma_over_side'], 'design': row['design'],
            'median_absolute_relative_D_error': float(np.median(recovery_error)) if recovered.size else None,
            'absolute_relative_D_error_iqr': np.quantile(recovery_error, [0.25, 0.75]).tolist() if recovered.size else None,
            'D_search_bound_hits': int(np.sum(near_bound)) if recovered.size else None,
            'D_search_bound_hit_fraction': float(np.mean(near_bound)) if recovered.size else None,
            'median_heldout_local_rmse': float(np.median(validation)) if validation else None,
            'heldout_local_rmse_iqr': np.quantile(validation, [0.25, 0.75]).tolist() if validation else None,
            'expected_data_likelihood_set': row['expected_data_profile']['sampled_likelihood_set'],
        })
    return summaries


def run():
    verify_closed_form()
    checks = verify_model()
    rows = cases_to_run()
    result = {'scope': 'Synthetic, model-matched feasibility benchmark with independent spatial discretizations.',
              'assumptions': 'Single dilute species; known exchange contrast, footprint width, alignment, and pressure input; one-coordinate periodic problem; independent Gaussian noise; unknown mean and local amplitudes.',
              'design': {'calibration_pressure_steps': CALIBRATION, 'withheld_pressure_steps': VALIDATION,
                         'observations_per_fit': len(TIMES), 'noise_sd': NOISE, 'D_search': D_LIMITS,
                         'true_source_amplitude': SOURCE_AMPLITUDE, 'true_local_gain': SPATIAL_GAIN,
                         'random_replicates': REPEATS, 'fit_points': 24, 'truth_points': 96,
                         'D_bound_natural_log_tolerance': BOUND_LOG_TOLERANCE,
                         'solver_settings': {'least_squares': TRF_OPTIONS, 'minimize_scalar': BOUNDED_OPTIONS}},
              'checks': checks, 'summary': summarize(rows), 'runs': rows,
              'exchange_shape_discrepancy': discrepancy_check()}
    path = Path(__file__).parent / 'results' / 'adsorption_inverse_benchmark.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    output = run()
    print(json.dumps(output['checks'], indent=2))
    for line in output['summary']:
        print(json.dumps(line))
