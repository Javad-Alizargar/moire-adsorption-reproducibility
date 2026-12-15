"""Render manuscript Figs. 3 and 4 from the saved inverse experiment."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np


MANUSCRIPT = Path(__file__).resolve().parents[1]
PROJECT = MANUSCRIPT.parent
sys.path.insert(0, str(PROJECT))

from adsorption_inverse_benchmark import exact_operator, fv_operator, PREDICT_TIMES


SOURCE = PROJECT / 'results' / 'adsorption_inverse_benchmark.json'
WIDTHS = [0.10, 0.20, 0.35]
BLUE = '#28548a'
TEAL = '#007d77'
RUST = '#b24626'
GREY = '#535f68'
INK = '#152334'
COLORS = [BLUE, TEAL, RUST]
SYMBOLS = ['o', 's', '^']
CASES = ['Uniform', 'Weak', 'Strong']


def pct_median(data, field, truth):
    return 100 * np.median([abs(fit[field] / truth - 1) for fit in data['fits']])


def fit_field(row, field):
    return np.array([fit[field] for fit in row['fits']])


def row_for(records, ci, wi, design):
    row = records[6 * ci + 2 * wi + (design == 'mixed')]
    assert row['blur_sigma_over_side'] == WIDTHS[wi] and row['design'] == design
    return row


def verify_inputs(record):
    assert len(record['summary']) == len(record['runs']) == 18
    for row, summary in zip(record['runs'], record['summary']):
        case = row['case']
        assert len(row['fits']) == record['design']['random_replicates'] == 24
        assert row['observations'] == record['design']['observations_per_fit'] == 32
        assert row['local_observations'] == (16 if row['design'] == 'mixed' else 0)
        assert case['name'] == summary['case']
        if row['fits'][0]['D_fit'] is None:
            assert summary['median_absolute_relative_D_error'] is None
            assert summary['median_heldout_local_rmse'] is None
            continue
        assert np.isclose(pct_median(row, 'D_fit', case['D']), 100 * summary['median_absolute_relative_D_error'])
        assert np.isclose(np.median(fit_field(row, 'heldout_local_rmse')), summary['median_heldout_local_rmse'])
        low, high = record['design']['D_search']
        fits = fit_field(row, 'D_fit')
        count = int(np.sum((np.abs(np.log(fits / low)) < 0.01) | (np.abs(np.log(fits / high)) < 0.01)))
        assert count == summary['D_search_bound_hits']


def layout():
    figure, panels = plt.subplots(3, 2, figsize=(6.70, 8.83), layout='constrained')
    figure.get_layout_engine().set(w_pad=0.05, h_pad=0.08, wspace=0.10, hspace=0.09)
    return figure, panels.ravel()


def panel(axis, heading, x, y):
    axis.set_title(heading, loc='left', pad=6)
    axis.set(xlabel=x, ylabel=y)
    axis.grid(axis='y', alpha=0.25, lw=0.6, zorder=0)


def blur_axis(axis):
    axis.set_xticks(WIDTHS, ['0.10', '0.20', '0.35'])
    axis.set_xlim(0.07, 0.38)


def rate_tick(axis, ticks):
    axis.set_xscale('log')
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    axis.xaxis.set_minor_locator(NullLocator())


def write_figure(figure, filename):
    out = MANUSCRIPT / 'figures'
    out.mkdir(exist_ok=True)
    figure.savefig(out / (filename + '.pdf'), metadata={'Creator': 'Moiré adsorption manuscript plotting script'})
    plt.close(figure)


def recovery_figure(record):
    figure, (a, b, c, d, e, f) = layout()
    rows = record['runs']
    summaries = record['summary']
    cases = [row_for(rows, ci, 0, 'mixed')['case'] for ci in range(3)]
    profile_rows = [row_for(rows, 0, wi, 'mixed') for wi in range(3)]
    mean_profile = np.array(row_for(rows, 0, 0, 'mean')['expected_data_profile']['points'])
    panel(a, 'A  Expected-data profile', r'Trial diffusivity $D$', r'$\Delta\chi^{2}$')
    a.axhline(3.84146, color='#85909b', lw=1.0, ls='-.')
    a.axvline(cases[0]['D'], color=INK, lw=0.9, ls=':')
    for case_row, color, width in zip(profile_rows, COLORS, WIDTHS):
        values = np.array(case_row['expected_data_profile']['points'])
        a.plot(values[:, 0], values[:, 1], color=color, label=f'{width:.2f}')
    a.plot(*mean_profile.T, color=GREY, lw=1.2, ls='--', label='Mean only')
    rate_tick(a, [0.003, 0.01, 0.03, 0.10, 0.20])
    a.set(xlim=(0.003, 0.20), ylim=(-0.38, 15), yticks=[0, 4, 8, 12])
    a.legend(loc='upper right', ncol=2, columnspacing=0.5, handlelength=1.2,
             frameon=True, facecolor='white', edgecolor='none', framealpha=0.93)

    panel(b, 'B  Diffusivity recovery', 'Footprint SD / cell side', 'Median absolute relative error (%)')
    panel(c, 'C  Profile-set width', 'Footprint SD / cell side', r'Upper bound / lower bound')
    panel(f, 'F  Response amplitudes', 'Footprint SD / cell side', 'Median / true value (%)')
    c.set_yscale('log')
    c.set_yticks([2, 5, 10, 20, 40, 66.7], ['2', '5', '10', '20', '40', '66.7'])
    c.yaxis.set_minor_locator(NullLocator())
    c.axhline(record['design']['D_search'][1] / record['design']['D_search'][0], ls=':', color=GREY, lw=0.9)
    bound_counts = []
    true_amplitude = record['design']['true_source_amplitude']
    true_excess = true_amplitude * record['design']['true_local_gain']
    for ci, (label, color, marker) in enumerate(zip(CASES, COLORS, SYMBOLS)):
        data = [row_for(rows, ci, wi, 'mixed') for wi in range(3)]
        mean = summaries[ci * 6]
        selected = summaries[ci * 6 + 1:ci * 6 + 6:2]
        error = [100 * s['median_absolute_relative_D_error'] for s in selected]
        intervals = [r['expected_data_profile']['sampled_likelihood_set'] for r in data]
        bounds = [s['D_search_bound_hits'] for s in selected]
        bound_counts.append([np.nan if ci == 0 else mean['D_search_bound_hits'], *bounds])
        b.plot(WIDTHS, error, color=color, marker=marker, label=label)
        if ci:
            b.axhline(100 * mean['median_absolute_relative_D_error'], color=color, ls='--', lw=0.9, alpha=0.62)
        c.plot(WIDTHS, [high / low for low, high in intervals], marker=marker, color=color, label=label)
        f.plot(WIDTHS, [100 * np.median(fit_field(r, 'amplitude_fit')) / true_amplitude for r in data],
               marker=marker, color=color, ls='--', lw=1.2)
        f.plot(WIDTHS, [100 * np.median(fit_field(r, 'contrast_amplitude_fit')) / true_excess for r in data],
               marker=marker, color=color)
    b.legend(loc='center left')
    b.set_ylim(0, 103)
    f.axhline(100, color='#85909b', ls=':', lw=0.9)
    f.plot([], [], color=INK, ls='--', label='Source')
    f.plot([], [], color=INK, label='Local excess')
    f.legend(loc='best', handlelength=1.6)
    for axis in b, c, f:
        blur_axis(axis)

    panel(d, 'D  Diffusivity bound hits', 'Design and footprint SD / side', '')
    d.grid(False)
    counts = np.array(bound_counts)
    heat = matplotlib.colormaps['Blues'].copy()
    heat.set_bad(color='#e7e9ed')
    # Draw filled polygons so the annotated count grid remains vector in PDF.
    d.pcolormesh(np.arange(5) - .5, np.arange(4) - .5, counts, vmin=0, vmax=16, cmap=heat)
    d.invert_yaxis()
    d.set_xticks(range(4), ['Mean', '0.10', '0.20', '0.35'])
    d.set_yticks(range(3), CASES)
    for i, j in np.ndindex(counts.shape):
        num = counts[i, j]
        label = 'NA' if np.isnan(num) else f'{num:.0f}/24'
        d.text(j, i, label, ha='center', va='center', color='white' if num >= 11 else INK, fontweight='semibold')
    for spine in d.spines.values():
        spine.set_visible(False)

    panel(e, 'E  Coupled rate estimates', r'Fitted $D$ / true $D$', r'Fitted $b$ / true $b$')
    for wi, (width, color, marker) in enumerate(zip(WIDTHS, COLORS, SYMBOLS)):
        row = row_for(rows, 2, wi, 'mixed')
        rate = fit_field(row, 'D_fit') / cases[2]['D']
        loss = fit_field(row, 'b_fit') / cases[2]['b']
        e.scatter(rate, loss, color=color, label=f'{width:.2f}', marker=marker, s=23, alpha=0.69, edgecolor='none')
    e.axvline(1, color=GREY, ls=':', lw=0.9)
    e.axhline(1, color=GREY, ls=':', lw=0.9)
    rate_tick(e, [0.07, 0.20, 0.50, 1, 2, 4])
    e.set_xlim(0.058, 5.2)
    e.legend(loc='best', title='Footprint', handletextpad=0.3)
    e.yaxis.set_major_locator(MaxNLocator(5))
    write_figure(figure, 'fig3-inverse-recovery')
    return {
        'mixed_median_abs_D_error_percent': [[100 * summaries[6 * ci + 2 * wi + 1]['median_absolute_relative_D_error']
                                             for wi in range(3)] for ci in range(3)],
        'boundary_hit_counts': [[None if np.isnan(v) else int(v) for v in row] for row in counts],
        'structural_na': 'Mean-only uniform-exchange data are independent of diffusivity.',
    }


def first_trial_forecast(axis, row, design):
    validation = design['withheld_pressure_steps']
    fit = row['fits'][0]
    case = row['case']
    width = row['blur_sigma_over_side']
    mean, contrast = exact_operator(case, width, PREDICT_TIMES, validation, points=design['truth_points'])
    truth = design['true_source_amplitude'] * (mean + design['true_local_gain'] * contrast)
    mean, contrast = fv_operator(case['side'], fit['D_fit'], fit['b_fit'], case['delta'], width,
                                 PREDICT_TIMES, validation, points=design['fit_points'])
    forecast = fit['amplitude_fit'] * mean + fit['contrast_amplitude_fit'] * contrast
    assert np.isclose(np.sqrt(np.mean((truth - forecast)**2)), fit['heldout_local_rmse'])
    axis.plot(PREDICT_TIMES, 100 * truth, color=INK, lw=2.0, label=f"Truth $D$={case['D']:.3f}")
    axis.plot(PREDICT_TIMES, 100 * forecast, color=RUST, lw=1.3, ls='--', label=f"Fit $D$={fit['D_fit']:.3f}")
    axis.legend(loc='best')
    return {'D_true': case['D'], 'D_fit': fit['D_fit'], 'heldout_RMSE_coverage_fraction': fit['heldout_local_rmse']}


def holdout_figure(record):
    figure, (a, b, c, d, e, f) = layout()
    rows = record['runs']
    summaries = record['summary']
    design = record['design']
    noise_pp = design['noise_sd'] * 100
    panel(a, 'A  Narrow-footprint forecast', 'Time (model units)', 'Local signal (pp coverage)')
    narrow_trial = first_trial_forecast(a, row_for(rows, 0, 0, 'mixed'), design)
    panel(b, 'B  Broad-footprint forecast', 'Time (model units)', 'Local signal (pp coverage)')
    broad_trial = first_trial_forecast(b, row_for(rows, 0, 2, 'mixed'), design)
    y_upper = max(a.get_ylim()[1], b.get_ylim()[1])
    for axis in a, b:
        axis.set_ylim(-0.04, y_upper)

    panel(c, 'C  Withheld forecast error', 'Footprint SD / cell side', 'Median RMSE (pp coverage)')
    panel(d, 'D  Forecast versus rate error', 'Median absolute relative D error (%)', 'Median RMSE (pp coverage)')
    for ci, (label, color, marker) in enumerate(zip(CASES, COLORS, SYMBOLS)):
        mixed = summaries[ci * 6 + 1:ci * 6 + 6:2]
        mean_rows = summaries[ci * 6:ci * 6 + 6:2]
        c.plot(WIDTHS, [100 * s['median_heldout_local_rmse'] for s in mixed], color=color,
               marker=marker, label=label)
        if ci:
            c.plot(WIDTHS, [100 * s['median_heldout_local_rmse'] for s in mean_rows], color=color,
                   marker=marker, ls='--', lw=1.2)
    for wi, (color, width) in enumerate(zip(COLORS, WIDTHS)):
        for ci, marker in enumerate(SYMBOLS):
            summary = summaries[ci * 6 + 2 * wi + 1]
            d.scatter(100 * summary['median_absolute_relative_D_error'], 100 * summary['median_heldout_local_rmse'],
                      marker=marker, color=color, s=31, label=f'{width:.2f}' if ci == 0 else None)
    c.set_yscale('log')
    c.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1], ['0.005', '0.01', '0.02', '0.05', '0.10'])
    c.yaxis.set_minor_locator(NullLocator())
    blur_axis(c)
    c.legend(loc='upper right', handlelength=1.4)
    d.axhline(noise_pp, color=GREY, lw=1.0, ls=':')
    d.set(xlim=(0, 102), ylim=(0, 0.023), yticks=[0, .005, .010, .015, .020])
    d.legend(loc='center left', title='Footprint', ncol=3, columnspacing=0.45, handletextpad=0.18)

    panel(e, 'E  Omitted exchange mode', 'Omitted harmonic / mean rate', 'Median signed relative D error (%)')
    panel(f, 'F  Forecasts under mismatch', 'Omitted harmonic / mean rate', 'Median RMSE (pp coverage)')
    stress = sorted(record['exchange_shape_discrepancy'], key=lambda row: row['second_exchange_harmonic'])
    levels = [r['second_exchange_harmonic'] for r in stress]
    st_colors = [BLUE, '#8b96a1', RUST]
    e.bar(levels, [100 * r['median_signed_relative_D_error'] for r in stress], width=0.055,
          color=st_colors, zorder=2)
    e.axhline(0, color=GREY, lw=0.9)
    f.bar(levels, [100 * r['median_heldout_local_rmse'] for r in stress], width=0.055,
          color=st_colors, zorder=2)
    f.axhline(noise_pp, color=GREY, ls=':', lw=0.9, label='Noise SD')
    f.legend(loc='best', handlelength=1.3)
    f.set(ylim=(0, 0.023), yticks=[0, .005, .010, .015, .020])
    for axis in e, f:
        axis.set_xticks(levels, ['−0.12', '0', '+0.12'])
    write_figure(figure, 'fig4-forecast-mismatch')
    return {
        'first_trial_narrow_uniform_case': narrow_trial,
        'first_trial_broad_uniform_case': broad_trial,
        'mixed_median_holdout_RMSE_coverage_pp': [[100 * summaries[6 * ci + 2 * wi + 1]['median_heldout_local_rmse']
                                                 for wi in range(3)] for ci in range(3)],
        'exchange_shape_discrepancy': stress,
    }


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.labelsize': 10,
                         'axes.titlesize': 11, 'axes.titleweight': 'semibold', 'legend.fontsize': 9.2,
                         'legend.title_fontsize': 9.2, 'legend.frameon': False, 'axes.labelcolor': INK,
                         'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#69747d', 'xtick.color': INK, 'ytick.color': INK,
                         'xtick.labelsize': 9.4, 'ytick.labelsize': 9.4, 'lines.linewidth': 1.6,
                         'lines.markersize': 4.6, 'pdf.fonttype': 42})
    payload = SOURCE.read_bytes()
    record = json.loads(payload)
    verify_inputs(record)
    evidence = {'source': SOURCE.relative_to(PROJECT).as_posix(), 'source_sha256': hashlib.sha256(payload).hexdigest(),
                'cases_in_order': CASES, 'footprint_widths_in_order': WIDTHS,
                'figure3': recovery_figure(record), 'figure4': holdout_figure(record)}
    (MANUSCRIPT / 'inverse-figure-evidence.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
