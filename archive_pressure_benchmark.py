"""Use the shape of an archived pressure trace to drive synthetic inversions.

The pressure, reflectivity and time values in the source are due to Tamtögl
et al. (Cambridge Apollo, DOI 10.17863/CAM.55076, CC BY 4.0). Pressure is
transformed into a dimensionless input. It is not a calibrated sample pressure
or a measurement of model coverage, and reflectivity does not enter the fit.
"""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.integrate import quad
from scipy.io import loadmat
from scipy.optimize import least_squares

from adsorption_inverse_benchmark import (
    BLURS, B_LIMITS, CALIBRATION, CASES, D_LIMITS, NOISE, PREDICT_TIMES,
    SOURCE_AMPLITUDE, SOURCE_CONTRAST, SPATIAL_GAIN, TIMES, VALIDATION,
    exact_operator, fv_operator, integrated_steps, observe, profile_diffusion,
    profile_linear,
)


ROOT = Path(__file__).resolve().parent
WATER = ROOT / 'data' / 'upstream' / 'cambridge-55076'
CSV = WATER / 'uptake_reflectivity_replay.csv'
ARCHIVE = WATER / 'HeH2OGR.zip'
OUTPUT = ROOT / 'results' / 'archive_pressure_benchmark.json'
TRACE_INDEX = 5
SOURCE_MEMBER = 'HeH2OGR/UptakeDiffraction/DosingData.mat'
BINS = 128
REPEATS = 128
SEED = 635050
END = 5.0
STARTS = [(0.012, 1.0), (0.085, 1.0)]
OPTIONS = dict(method='trf', jac='2-point', ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=120)


def read_pressure_trace():
    """Confirm the pressure and timings in the tidy CSV against the MAT data."""
    source = json.loads((WATER / 'provenance.json').read_text(encoding='utf-8'))
    archive_sha256 = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert archive_sha256 == source['archive']['sha256']
    rows = np.genfromtxt(CSV, delimiter=',', names=True)
    trace = rows[rows['matlab_trace_index'] == TRACE_INDEX]
    time = trace['time_from_plot_origin_s']
    pressure = trace['extractor_pressure_mbar']
    with ZipFile(ARCHIVE) as archive:
        raw = loadmat(BytesIO(archive.read(SOURCE_MEMBER)), simplify_cells=True)
    i = TRACE_INDEX - 1
    assert np.array_equal(time, raw['time'][i] - 60.0)
    assert np.array_equal(pressure, raw['pressure_extractor'][i] * raw['ionisation_factor'])
    assert np.all(trace['nominal_temperature_K'] == 130)
    assert np.all(np.diff(time) > 0) and np.all(pressure > 0)
    return time, pressure, archive_sha256


def as_protocol(edges, levels):
    """Map consecutive zero-order held levels to the benchmark's step changes."""
    times = edges / edges[-1] * END
    changes = np.diff(np.r_[0.0, levels, 0.0])
    return [tuple(row) for row in np.column_stack((times, changes)) if row[1] != 0.0]


def integrated_pressure(protocol):
    """Integrate the piecewise constant input over the full model window."""
    times, jumps = np.array(protocol).T
    return float(np.dot(jumps, END - times))


def archive_protocol(time, pressure):
    """Average the nonnegative normalized drive over an equal model-time grid."""
    baseline = float(np.median(pressure[time < 0.0]))
    source_index = np.searchsorted(time, 0.0, side='right') - 1
    raw_edges = np.r_[0.0, time[source_index + 1:]]
    excess = np.maximum(0.0, pressure[source_index:] - baseline)
    peak_excess = float(np.max(excess))
    levels = (excess / peak_excess)[:-1]
    assert len(levels) + 1 == len(raw_edges) and np.all((0.0 <= levels) & (levels <= 1.0))
    raw_area = np.r_[0.0, np.cumsum(levels * np.diff(raw_edges))]
    # Within each held sample interval its integral is exactly linear.
    edges = np.linspace(0.0, raw_edges[-1], BINS + 1)
    means = np.diff(np.interp(edges, raw_edges, raw_area)) / np.diff(edges)
    assert np.isclose(np.dot(means, np.diff(edges)), raw_area[-1], rtol=1e-14, atol=0.0)
    assert np.all((0.0 <= means) & (means <= 1.0 + 1e-14))
    meta = {
        'temperature_K': 130, 'matlab_trace_index': TRACE_INDEX, 'archived_records': len(time),
        'archive_plot_time_s': [float(time[0]), float(time[-1])],
        'time_window_used_s': [0.0, float(time[-1])], 'pressure_baseline_mbar': baseline,
        'peak_pressure_excess_mbar': peak_excess, 'pressure_bins': BINS,
        'dimensionless_time_window': [0.0, END], 'bin_edges_dimensionless': (edges / edges[-1] * END).tolist(),
        'bin_means_dimensionless': means.tolist(),
        'dimensionless_pressure_integral': float(raw_area[-1] / edges[-1] * END),
    }
    return as_protocol(edges, means), as_protocol(raw_edges, levels), meta


def verify_forcing(case, protocol, raw_protocol, meta):
    """Check time integration independently and quantify the binning effect."""
    q2 = 16.0 * np.pi**2 / (3.0 * case['side']**2)
    rates = np.array([case['b'], case['b'] + case['D'] * q2])
    edges, levels = np.array(meta['bin_edges_dimensionless']), meta['bin_means_dimensionless']

    def convolve(t, r):
        # Integrate against the bin representation, rather than steps/jumps.
        return quad(lambda s: levels[np.searchsorted(edges, s, side='right') - 1] * np.exp(-r * (t - s)),
                    0.0, t, points=edges[(edges > 0.0) & (edges < t)],
                    epsabs=1e-12, epsrel=1e-12, limit=len(edges) + 5)[0]

    moments = integrated_steps(rates, TIMES, protocol)
    by_quad = np.array([[convolve(t, r) for r in rates] for t in TIMES])
    quadrature_error = float(np.max(np.abs(moments - by_quad)))
    assert quadrature_error < 5e-13
    response = SOURCE_CONTRAST * np.exp(-0.5 * q2 * (min(BLURS) * case['side'])**2)
    mean, excess = exact_operator(case, min(BLURS), TIMES, protocol)
    fft_error = float(np.max(np.abs(np.c_[mean, excess] - moments * [1.0, response])))
    assert fft_error < 1e-10
    raw_moments = integrated_steps(rates, TIMES, raw_protocol)
    # Use the narrowest footprint to verify the most sensitive local channel.
    trace_difference = SOURCE_AMPLITUDE * ((moments - raw_moments) @ [1.0, SPATIAL_GAIN * response])
    maximum = float(np.max(np.abs(trace_difference)))
    assert maximum < NOISE
    # For the illustrative uniform-exchange case, the mean is still exactly
    # insensitive to D for the new waveform, independent of its shape.
    d_min_mean = exact_operator({**case, 'D': D_LIMITS[0]}, min(BLURS), TIMES, protocol)[0]
    d_max_mean = exact_operator({**case, 'D': D_LIMITS[1]}, min(BLURS), TIMES, protocol)[0]
    null_error = float(np.max(np.abs(d_min_mean - d_max_mean)))
    assert null_error < 1e-10
    return {'quadrature_max_mode_difference': quadrature_error, 'fft_truth_max_mode_difference': fft_error,
            'binned_vs_unbinned_narrow_local_trace_max_coverage_difference': maximum,
            'mean_null_max_difference_unit_source': null_error}


def summarize(fits, truth):
    estimates = np.array([row['D'] for row in fits])
    errors = np.abs(estimates / truth - 1.0)
    heldout_rmse = [row['heldout_local_rmse'] for row in fits]
    lower_hits = np.count_nonzero(np.log(estimates / D_LIMITS[0]) < 0.01)
    upper_hits = np.count_nonzero(np.log(D_LIMITS[1] / estimates) < 0.01)
    return {'absolute_relative_D_error_q25_q50_q75': np.quantile(errors, [0.25, 0.5, 0.75]).tolist(),
            'heldout_local_rmse_q25_q50_q75': np.quantile(heldout_rmse, [0.25, 0.5, 0.75]).tolist(),
            'lower_bound_hits': int(lower_hits), 'upper_bound_hits': int(upper_hits),
            'bound_hit_fraction': float((lower_hits + upper_hits) / len(fits))}


def run_condition(case, blur, protocol, noise):
    mask = np.arange(len(TIMES)) % 2 == 1
    true_mean, true_excess = exact_operator(case, blur, TIMES, protocol)
    calibration = observe(true_mean, true_excess, mask, SPATIAL_GAIN)
    v_mean, v_excess = exact_operator(case, blur, PREDICT_TIMES, VALIDATION)
    heldout = SOURCE_AMPLITUDE * (v_mean + SPATIAL_GAIN * v_excess)
    log_bounds = np.log([[D_LIMITS[0], B_LIMITS[0]], [D_LIMITS[1], B_LIMITS[1]]])

    def forward(parameters):
        d, b = np.exp(parameters)
        return fv_operator(case['side'], d, b, case['delta'], blur, TIMES, protocol)

    def residual(parameters, data):
        fitted, _ = profile_linear(*forward(parameters), mask, data)
        return (fitted - data) / NOISE

    expected_profile = profile_diffusion(lambda parameters: residual(parameters, calibration))
    fits = []
    for error in noise:
        observed = calibration + error
        candidates = [least_squares(residual, np.log(start), args=(observed,), bounds=log_bounds, **OPTIONS)
                      for start in STARTS]
        fit = min(candidates, key=lambda f: f.cost)
        if not fit.success:
            raise RuntimeError(f'Archive waveform fit did not converge: {fit.message}')
        d, b = np.exp(fit.x)
        _, (a, beta) = profile_linear(*forward(fit.x), mask, observed)
        m, x = fv_operator(case['side'], d, b, case['delta'], blur, PREDICT_TIMES, VALIDATION)
        heldout_local_rmse = np.sqrt(np.mean((a * m + beta * x - heldout)**2))
        fits.append(dict(D=float(d), b=float(b), A=a, beta=beta, chi_square=float(2 * fit.cost),
                         heldout_local_rmse=float(heldout_local_rmse)))
    return {'sigma_over_L': blur, 'summary': summarize(fits, case['D']),
            'expected_data_profile': expected_profile, 'fits': fits}


def main():
    time, pressure, archive_sha256 = read_pressure_trace()
    archive, raw, meta = archive_protocol(time, pressure)
    case = CASES[0]
    checks = verify_forcing(case, archive, raw, meta)
    noise = np.random.default_rng(SEED).normal(0.0, NOISE, (REPEATS, len(TIMES)))
    archive_integral = integrated_pressure(archive)
    ideal_integral = integrated_pressure(CALIBRATION)
    dose_scale = archive_integral / ideal_integral
    matched = [(t, dose_scale * jump) for t, jump in CALIBRATION]
    assert np.isclose(integrated_pressure(matched), archive_integral, rtol=5e-15, atol=0.0)
    protocols = {'archive': archive, 'ideal': CALIBRATION, 'ideal_equal_dose': matched}
    runs = {label: [run_condition(case, blur, protocol, noise) for blur in BLURS]
            for label, protocol in protocols.items()}
    result = {
        'scope': 'Synthetic inversion at uniform exchange. Only one calibration pressure waveform shape derives from an experimental trace.',
        'source': {'dataset': 'https://doi.org/10.17863/CAM.55076', 'license': 'CC BY 4.0',
                   'zip_member': SOURCE_MEMBER, 'sha256': archive_sha256,
                   'selection': 'This trace includes a resolved rise, variable high-pressure segment and fall on one clock.',
                   **meta},
        'calibration_protocols': protocols,
        'pressure_integrals': {label: integrated_pressure(protocol) for label, protocol in protocols.items()},
        'design': {'synthetic_case': case, 'repeats': REPEATS, 'seed': SEED, 'readouts': len(TIMES),
                   'local_readouts': len(TIMES) // 2, 'noise_SD_coverage': NOISE,
                   'heldout_protocol': VALIDATION, 'optimizer_options': OPTIONS, 'starts': STARTS,
                   'bounds': {'D': D_LIMITS, 'b': B_LIMITS}, 'equal_dose_ideal_scale': dose_scale},
        'checks': checks, 'runs': runs,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'source': {k: v for k, v in meta.items() if not isinstance(v, list)}, 'checks': checks,
                      'summaries': {key: [row['summary'] for row in v] for key, v in runs.items()}}, indent=2))


if __name__ == '__main__':
    main()
