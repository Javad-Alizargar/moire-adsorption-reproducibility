"""Independent quadrature and linear-algebra checks for the analytical results."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad


PROJECT = Path(__file__).resolve().parents[2]
Q2 = 16 * np.pi**2 / 3
A, RHO, B, D = 0.018, 0.65, 1.0, 0.03
T = np.linspace(0.06, 5, 32)
PRESSURE = [(0.0, 0.55), (0.6, 1.25), (2.2, 0.45), (3.1, 0.0)]


def integral(decay_rate, t, derivative=False):
    value = 0.0
    for i, (start, level) in enumerate(PRESSURE):
        stop = min(t, PRESSURE[i + 1][0]) if i + 1 < len(PRESSURE) else t
        if stop <= start:
            break
        if derivative:
            value += level * quad(lambda s: -(t - s) * np.exp(-decay_rate * (t - s)), start, stop)[0]
        else:
            value += level * quad(lambda s: np.exp(-decay_rate * (t - s)), start, stop)[0]
    return value


def project_out(vector, nuisance):
    coefficients = np.linalg.lstsq(nuisance, vector, rcond=None)[0]
    return vector - nuisance @ coefficients


def saturation_check():
    """Apply the full-grid step generator twice to the initial source."""
    points = 64
    mode = np.cos(2 * np.pi * np.arange(points) / points)
    wave_sq = Q2 * np.fft.fftfreq(points, d=1 / points)**2
    rate = A * 1.25
    d_values = (0.003, 0.20)
    checks = []
    for contrast in (0.0, RHO):
        adsorption = rate * (1 + contrast * mode)
        derivatives = []
        for diffusivity in d_values:
            def generator(field):
                curvature = np.fft.ifft(-wave_sq * np.fft.fft(field)).real
                return diffusivity * curvature - (B + adsorption) * field

            derivatives.append(float(generator(generator(adsorption)).mean()))
        measured = derivatives[1] - derivatives[0]
        expected = (d_values[1] - d_values[0]) * rate**2 * contrast**2 * Q2 / 2
        np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=1e-16)
        checks.append({"adsorption_contrast": contrast, "mean_third_derivative_difference": measured,
                       "analytical_difference": expected})
    return checks


def run():
    pmax = max(level for _, level in PRESSURE)
    rates = [B, B + D * Q2]
    signals = [np.array([integral(r, t) for t in T]) for r in rates]
    derivatives = [np.array([integral(r, t, derivative=True) for t in T]) for r in rates]
    widths = [0.10, 0.20, 0.35]
    output = {'forecast_bound_max_ratio': 0.0, 'profile_information': []}
    for sigma in widths:
        transfer = np.exp(-0.5 * Q2 * sigma**2)
        base = A * derivatives[0]
        contrast = A * RHO * transfer * derivatives[1]
        nuisance = np.zeros((2 * len(T), 2))
        nuisance[:len(T), 0] = signals[0]
        nuisance[len(T):, 1] = signals[1]
        rate_design = np.column_stack([np.r_[base, contrast], np.r_[np.zeros_like(base), Q2 * contrast]])
        profiled_design = project_out(rate_design, nuisance)
        info = profiled_design.T @ profiled_design
        mean_info = np.linalg.norm(project_out(base, signals[0][:, None]))**2
        contrast_info = np.linalg.norm(project_out(contrast, signals[1][:, None]))**2
        direct = info[1, 1] - info[0, 1]**2 / info[0, 0]
        formula = Q2**2 * mean_info * contrast_info / (mean_info + contrast_info)
        assert np.isclose(direct, formula, rtol=1e-12)
        output['profile_information'].append({'sigma_over_side': sigma, 'profiled_D_information_unit_noise': float(formula)})
        for d1, d2 in [(0.003, 0.30), (0.03, 0.04), (0.01, 0.016)]:
            rates_trial = B + np.asarray([d1, d2]) * Q2
            observations = [np.array([integral(rate, t) for t in T]) for rate in rates_trial]
            largest_change = np.max(np.abs(observations[0] - observations[1])) * A * RHO * transfer
            limit = A * RHO * transfer * pmax * Q2 * abs(d1 - d2) / rates_trial.min()**2
            assert largest_change <= limit
            output['forecast_bound_max_ratio'] = max(float(largest_change / limit), output['forecast_bound_max_ratio'])
    assert all(row['profiled_D_information_unit_noise'] > 0 for row in output['profile_information'])
    output['langmuir_step_onset'] = saturation_check()
    destination = PROJECT / 'results' / 'manuscript_analytical_audit.json'
    destination.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print('Verified by independent quadrature and nuisance projection:', output)


if __name__ == '__main__':
    run()
