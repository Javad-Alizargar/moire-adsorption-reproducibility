"""Plot the real pressure input, synthetic inversion, and archived readouts.

Archived traces: Tamtögl et al., Cambridge Apollo, DOI 10.17863/CAM.55076
(CC BY 4.0). Panels A, C and D transform or replot those data. Panel B
uses the dimensionless synthetic finite-volume inversion.
"""

import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter


MANUSCRIPT = Path(__file__).resolve().parents[1]
RESULT = MANUSCRIPT.parent / 'results' / 'archive_pressure_benchmark.json'
WATER = MANUSCRIPT.parent / 'data' / 'upstream' / 'cambridge-55076'
REPLAY = WATER / 'water_kinetics_replay.json'
DOSING = WATER / 'uptake_reflectivity_replay.csv'
K_B_MEV = 0.08617333262
TEAL = '#087C78'
CHARCOAL = '#273644'
SLATE = '#667787'
ORANGE = '#AD4D29'
BLUE = '#4D62A7'


def panel(axis, label, title):
    axis.set_title(f'{label}   {title}', loc='left', pad=8)
    axis.grid(axis='y', color='#A0AEBA', alpha=0.25, lw=0.55)
    axis.set_axisbelow(True)


def forcing(axis, result, trace):
    info = result['source']
    end = info['time_window_used_s'][-1]
    actual_p = np.maximum(trace['extractor_pressure_mbar'] - info['pressure_baseline_mbar'], 0.0)
    actual_p /= info['peak_pressure_excess_mbar']
    axis.plot(trace['time_from_plot_origin_s'] / end * 5.0, actual_p, color=TEAL, lw=0.6, alpha=0.40)
    axis.stairs(info['bin_means_dimensionless'], info['bin_edges_dimensionless'], color=TEAL, lw=1.45,
                baseline=None, label='Archive input')
    changes = np.array(result['calibration_protocols']['ideal'])
    axis.step(np.r_[changes[:, 0], 5.0], np.r_[changes[:, 1].cumsum(), 0.0], where='post',
              color=SLATE, lw=1.15, ls='--', label='Ideal steps')
    axis.set(xlabel='Model time (dimensionless)', ylabel='Input level (dimensionless)', xlim=(0, 5), ylim=(-0.05, 1.09))
    axis.legend(loc='upper right', handlelength=1.5)


def recovery(axis, result):
    evidence = {}
    for label, color, marker, shift in [('archive', TEAL, 'o', -0.008), ('ideal', SLATE, '^', 0.008)]:
        rows = result['runs'][label]
        width = np.array([row['sigma_over_L'] for row in rows])
        values = np.array([row['summary']['absolute_relative_D_error_q25_q50_q75'] for row in rows]) * 100.0
        x = width + shift
        axis.errorbar(x, values[:, 1], yerr=np.stack([values[:, 1] - values[:, 0], values[:, 2] - values[:, 1]]),
                      lw=1.15, marker=marker, capsize=2, color=color, ms=3.8,
                      ls='-' if label == 'archive' else '--', label=label.capitalize())
        evidence[label] = {'sigma_over_L': width.tolist(), 'q25_median_q75_abs_D_error_percent': values.tolist()}
    axis.set(xlabel=r'Footprint width, $\sigma/L$', ylabel='Absolute relative error in $D$ (%)', yscale='log',
             xticks=width, xlim=(0.075, 0.377))
    axis.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 600]))
    axis.yaxis.set_major_formatter(ScalarFormatter())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.legend(loc='upper left', handlelength=1.5)
    return evidence


def echo(axis, replay):
    branches = [b for b in replay['arrhenius'] if b['level_last_five_points']]
    figures = []
    for branch, color, marker in zip(branches, [BLUE, ORANGE], ['o', '^']):
        samples = branch['grouped_results']
        temp = np.array([row['temperature_K'] for row in samples])
        x = 1000.0 / temp
        rate = np.array([row['alpha_ps_inverse'] for row in samples])
        width = np.array([row['alpha_68pct_half_width'] for row in samples])
        log_rate = np.log(rate * 1000)
        yerr = np.stack([np.log(rate / (rate - width)), np.log((rate + width) / rate)])
        fit = branch['arrhenius_regressions'][0]
        tt = np.linspace(x.min(), x.max(), 100)
        line = np.log(1000 * fit['alpha0_ps_inverse']) - fit['Ea_meV'] * tt / (1000 * K_B_MEV)
        assert fit['weighting'] == 'script_inverse_half_width'
        axis.errorbar(x, log_rate, yerr=yerr, fmt=marker, color=color, ms=4.0, lw=0.85, capsize=1.7,
                      label=fr"$\Delta K$ = {branch['delta_K_nominal_A_inverse']:.2f} $\mathrm{{\AA}}^{{-1}}$")
        axis.plot(tt, line, color=color, lw=1.1)
        figures.append({'delta_K_A_inverse': branch['delta_K_nominal_A_inverse'], 'temperature_K': temp.tolist(),
                        'rate_ps_inverse': rate.tolist(), 'half_width_ps_inverse': width.tolist(), 'fit': fit})
    axis.set(xlabel=r'$1000/T$ (K$^{-1}$)', ylabel=r'$\ln(\alpha/\mathrm{ns}^{-1})$')
    axis.legend(loc='upper right', handlelength=1.35)
    return figures


def main():
    result = json.loads(RESULT.read_text(encoding='utf-8'))
    replay = json.loads(REPLAY.read_text(encoding='utf-8'))
    assert result['source']['sha256'] == replay['archive_sha256']
    rows = np.genfromtxt(DOSING, delimiter=',', names=True)
    trace = rows[rows['matlab_trace_index'] == result['source']['matlab_trace_index']]
    assert len(trace) == result['source']['archived_records']
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': CHARCOAL, 'axes.edgecolor': SLATE,
                         'axes.titlesize': 10, 'axes.titleweight': 'semibold',
                         'legend.frameon': False, 'legend.fontsize': 7.75,
                         'text.color': CHARCOAL, 'xtick.color': CHARCOAL, 'ytick.color': CHARCOAL,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.55), layout='constrained')
    a, b, c, d = axes.ravel()
    panel(a, 'A', 'Pressure histories used as model inputs')
    panel(b, 'B', 'Synthetic diffusivity recovery')
    panel(c, 'C', 'Wavevector-resolved spin-echo replay')
    panel(d, 'D', 'Specular reflectivity during dosing')

    forcing(a, result, trace)
    recovery_evidence = recovery(b, result)
    echo_evidence = echo(c, replay)
    time = trace['time_from_plot_origin_s']
    reflection = trace['specular_reflection_over_I0']
    assert np.isclose(np.mean(reflection[:10]), 1.0, atol=1e-13)
    d.axvline(0, color=SLATE, lw=0.7, ls=':')
    d.plot(time, reflection, lw=1.25, color=TEAL, label='130 K archive')
    d.set(xlabel='Time from archive plot origin (s)', ylabel=r'Normalized reflectivity $I/I_0$', xlim=(-85, 2820))
    d.legend(loc='best', handlelength=1.5)
    fig.savefig(MANUSCRIPT / 'figures' / 'fig6-archive-pressure.pdf', dpi=240,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    evidence = {
        'archive': {'doi': result['source']['dataset'], 'license': result['source']['license'],
                    'sha256': result['source']['sha256'], 'pressure_benchmark_sha256': hashlib.sha256(RESULT.read_bytes()).hexdigest()},
        'A': {'purpose': 'Archive gauge shape and ideal calibration history in dimensionless model time.',
              'pressure_source': result['source'], 'ideal_steps': result['calibration_protocols']['ideal']},
        'B': {'purpose': 'Synthetic absolute relative diffusivity error. Markers show medians and whiskers show IQRs.',
              'repeats': result['design']['repeats'], 'series': recovery_evidence},
        'C': {'purpose': 'Two HeSE momentum-transfer channels, not a Gaussian spatial footprint or model coverage.',
              'series': echo_evidence},
        'D': {'purpose': 'Specular reflectivity recorded during the same 130 K dosing run as panel A.',
              'count': len(trace), 'trace_index': result['source']['matlab_trace_index'],
              'clock_interval_s': [float(time[0]), float(time[-1])],
              'normalization': 'Attenuator-corrected intensity normalized to the mean first ten samples.'},
    }
    (MANUSCRIPT / 'archive-pressure-figure-evidence.json').write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
