"""Replay the authors' archived graphene/Ni(111) case from HeH2OGR.zip.

Requires Python, NumPy and SciPy. Reads in place and verifies the archive.
Derived files are separate from the unchanged Cambridge source archive.
"""

import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.optimize import curve_fit
from scipy.stats import t as student_t


HERE = Path(__file__).resolve().parent
SHA256 = '3aacef439a6815af82d3622ac89a4b9ceca10238162eb224df45322a3fc9ceec'
K_B_MEV = 0.08617333262
TEMPERATURE = np.array([113.0, 118.0, 125.0, 130.0])
# IDs and windows are specified by the authors' plot_Arrhenius.m file.
CHANNELS = (
    (0.22, ((10769,), (10771,), (10615,), (10564,)), (12.0, 10.0, 12.0, 12.0)),
    (0.55, ((10768,), (10767,), (10607, 10621), (10557, 10571)), (12.0,) * 4),
)


def read_member(archive, member):
    return loadmat(BytesIO(archive.read('HeH2OGR/' + member)), simplify_cells=True)


def polarisation(time, amplitude, rate, offset):
    return amplitude * np.exp(-rate * time) + offset


def rate_fit(archive, run_id, cutoff, level_tail):
    run = read_member(archive, f'dynamics/dy{run_id:06}.mat')['data']
    time = run['xdata']
    signal = run['ydata'].copy()
    if level_tail:
        signal[-5:] = signal[-5:].mean()
    keep = time > cutoff
    time, signal = time[keep], signal[keep]
    parameters, cov = curve_fit(
        polarisation, time, signal, p0=(0.5, 0.05, signal.min()),
        bounds=((0.0, 0.0, 0.0), (1.0, 0.5, 0.6)),
        maxfev=1000, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    rate = parameters[1]
    half_width = student_t.ppf(0.84, len(time) - 3) * np.sqrt(cov[1, 1])
    rms = np.sqrt(np.mean((signal - polarisation(time, *parameters)) ** 2))
    return dict(run_id=run_id, delta_K_A_inverse=float(abs(run['dK'])), cutoff_ps=cutoff,
                points=len(time), alpha_ps_inverse=float(rate), alpha_68pct_half_width=float(half_width),
                amplitude=float(parameters[0]), offset=float(parameters[2]), rms_polarisation=float(rms))


def fit_arrhenius(rate, half_width, weighting):
    # Half-width weighting follows plot_Arrhenius.m. The propagated alternative
    # estimates relative uncertainty after taking log(rate).
    weights = {'script_inverse_half_width': 1.0 / half_width,
               'propagated_log_inverse_variance': (rate / half_width) ** 2}[weighting]
    x = np.column_stack((1.0 / TEMPERATURE, np.ones_like(TEMPERATURE)))
    root = np.sqrt(weights)
    design = x * root[:, None]
    coeff, _, rank, _ = np.linalg.lstsq(design, np.log(rate) * root, rcond=None)
    if rank != 2:
        raise ValueError('Rank-deficient Arrhenius design')
    residual = np.log(rate) - x @ coeff
    df = len(rate) - 2
    variance = np.dot(weights, residual**2) / df
    coefficient_covariance = np.linalg.inv(design.T @ design) * variance
    return dict(weighting=weighting, Ea_meV=float(-K_B_MEV * coeff[0]),
                Ea_regression_SE_meV=float(K_B_MEV * np.sqrt(coefficient_covariance[0, 0])),
                alpha0_ps_inverse=float(np.exp(coeff[1])), regression_dof=df)


def replay_channel(archive, transfer, run_groups, cutoffs, level_tail):
    aggregate = []
    for temperature, run_ids, cutoff in zip(TEMPERATURE, run_groups, cutoffs):
        fits = [rate_fit(archive, run_id, cutoff, level_tail) for run_id in run_ids]
        rate = np.mean([fit['alpha_ps_inverse'] for fit in fits])
        # Faithful to the author's repeat aggregation. This is not a bound on
        # inter-run heterogeneity, and only one or two runs occur per point.
        half_width = np.mean([fit['alpha_68pct_half_width'] for fit in fits]) / np.sqrt(len(fits))
        aggregate.append(dict(temperature_K=temperature, alpha_ps_inverse=float(rate),
                              alpha_68pct_half_width=float(half_width), runs=fits))
    rates = np.array([row['alpha_ps_inverse'] for row in aggregate])
    half_widths = np.array([row['alpha_68pct_half_width'] for row in aggregate])
    regressions = [fit_arrhenius(rates, half_widths, choice)
                   for choice in ('script_inverse_half_width', 'propagated_log_inverse_variance')]
    return dict(delta_K_nominal_A_inverse=transfer, level_last_five_points=level_tail,
                grouped_results=aggregate, arrhenius_regressions=regressions)


def replay_uptake(archive, destination):
    source = read_member(archive, 'UptakeDiffraction/DosingData.mat')
    series_summary = []
    with destination.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('matlab_trace_index', 'nominal_temperature_K', 'time_from_plot_origin_s',
                         'specular_reflection_over_I0', 'extractor_pressure_mbar'))
        for index in (7, 6, 10, 5, 3):
            j = index - 1
            nominal_temperature = int(source['Tsurf'][j])
            time = source['time'][j] - 60.0
            counts = source['counts'][j] * source['attenuation_factor'][j]
            reflection = counts / np.mean(counts[:10])
            pressure = source['pressure_extractor'][j] * source['ionisation_factor']
            for values in zip(time, reflection, pressure):
                writer.writerow((index, nominal_temperature, *values))
            series_summary.append(dict(matlab_trace_index=index, nominal_temperature_K=nominal_temperature,
                                       number_of_points=len(time), minimum_reflection=float(np.min(reflection)),
                                       normalization='mean of first ten corrected intensity samples'))
    return series_summary


def main():
    path = HERE / 'HeH2OGR.zip'
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError('Archive differs from the verified Cambridge source')
    with ZipFile(path) as archive:
        arrhenius = [replay_channel(archive, *channel, level_tail)
                     for level_tail in (True, False) for channel in CHANNELS]
        uptake = replay_uptake(archive, HERE / 'uptake_reflectivity_replay.csv')

    result = dict(dataset_doi='10.17863/CAM.55076', article_doi='10.1038/s41467-021-23226-5',
                  archive_sha256=SHA256, scope='Water on graphene/Ni(111) in UHV at cryogenic temperatures',
                  original_fig4a_report=dict(activation_energy_meV=60, one_sigma_meV=4, coverage_ML=0.07),
                  arrhenius=arrhenius, uptake=uptake,
                  method_notes=[
                      'Exp fits follow the supplied windows, bounds, and optional last-five-point leveling.',
                      'Arrhenius intercept is estimated freely. The MATLAB script has an erroneous nonpositive intercept bound with the plotted ns^-1 ordinate.',
                      'Arrhenius SE is residual-based and within-channel only, with two residual degrees of freedom.',
                      'Uptake replay applies plot_dosing.m conversions to archived traces. Reflectivity is not a calibrated mass or coverage observation.',
                      'Neither output is a calibration of twisted bilayer graphene or atmospheric humidity.',
                  ])
    with (HERE / 'water_kinetics_replay.json').open('w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for channel in arrhenius:
        print(f"{channel['delta_K_nominal_A_inverse']:.2f} inverse Angstrom, "
              f"level_tail={channel['level_last_five_points']}: "
              f"Ea={channel['arrhenius_regressions'][0]['Ea_meV']:.3f} meV")


if __name__ == '__main__':
    main()
