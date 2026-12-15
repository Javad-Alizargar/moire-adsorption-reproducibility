"""Plot the independent cryogenic graphene/Ni(111) measurement controls.

Source: Tamtögl et al., University of Cambridge Apollo, CC BY 4.0 except
where indicated in the record, https://doi.org/10.17863/CAM.55076.
Related paper: https://doi.org/10.1038/s41467-021-23226-5.
The plotted curves are original renderings of the archive or of our replay.
"""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.io import loadmat


MANUSCRIPT = Path(__file__).resolve().parents[1]
FIGURES = MANUSCRIPT / 'figures'
WATER = MANUSCRIPT.parent / 'data' / 'upstream' / 'cambridge-55076'
ARCHIVE = WATER / 'HeH2OGR.zip'
REPLAY = WATER / 'water_kinetics_replay.json'
DOSING = WATER / 'uptake_reflectivity_replay.csv'
COLORS = ('#087C78', '#4D62A7', '#B45235', '#694B91', '#7D6B28')
NEUTRAL = '#273644'
DIM = '#536171'
K_B_MEV = 0.08617333262
DPI = 250


def new_figure():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelcolor': NEUTRAL, 'axes.edgecolor': DIM,
        'axes.titleweight': 'semibold', 'axes.titlesize': 9.8,
        'xtick.color': NEUTRAL, 'ytick.color': NEUTRAL,
        'legend.frameon': False, 'legend.fontsize': 7.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return plt.subplots(3, 2, figsize=(7.2, 7.8), layout='constrained')


def title(axis, letter, heading):
    axis.set_title(f'{letter}   {heading}', loc='left', pad=7)
    axis.grid(axis='y', color='#A0AEBA', alpha=0.21, lw=0.55)
    axis.set_axisbelow(True)


def load_series(archive, run_id):
    member = f'HeH2OGR/dynamics/dy{run_id:06}.mat'
    data = loadmat(BytesIO(archive.read(member)), simplify_cells=True)['data']
    return data['xdata'], data['ydata']


def fitted_polarisation(delay, parameters):
    return parameters['amplitude'] * np.exp(-parameters['alpha_ps_inverse'] * delay) + parameters['offset']


def time_axis(axis):
    axis.set_xscale('symlog', linthresh=1.0)
    axis.set(xlim=(-0.06, 670), xlabel='Spin-echo time (ps)', xticks=[0, 1, 10, 100, 600])
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _index: f'{value:g}'))
    axis.xaxis.set_minor_locator(NullLocator())


def draw_echo_fit(axis, archive, run, color, marker, label):
    delay, observed = load_series(archive, run['run_id'])
    cutoff = run['cutoff_ps']
    include = delay > cutoff
    leveled = observed.copy()
    leveled[-5:] = leveled[-5:].mean()
    # Circles show the points used for the replay after the author's tail
    # treatment; open markers show the omitted early values as archived.
    axis.scatter(delay[~include], observed[~include], s=10, facecolors='none',
                 edgecolors=[color], linewidths=0.65, marker=marker, alpha=0.7)
    axis.scatter(delay[include], leveled[include], s=10, c=[color], marker=marker, alpha=0.81)
    sampling = np.geomspace(cutoff, delay[-1], 160)
    axis.plot(sampling, fitted_polarisation(sampling, run), color=color, lw=1.25, label=label)
    residual = leveled[include] - fitted_polarisation(delay[include], run)
    assert np.isclose(np.sqrt(np.mean(residual**2)), run['rms_polarisation'], rtol=0.0, atol=1e-13)
    return delay[include], residual


def echo_figure(replay):
    fig, axes = new_figure()
    a, b, c, d, e, f = axes.ravel()
    channels = replay['arrhenius'][:2]
    assert all(branch['level_last_five_points'] for branch in channels)
    fits_125 = [run for branch in channels for sample in branch['grouped_results']
                if sample['temperature_K'] == 125.0 for run in sample['runs']]
    assert [run['run_id'] for run in fits_125] == [10615, 10607, 10621]
    series = [(a, COLORS[0], 'o'), (b, COLORS[1], 's'), (b, COLORS[2], '^')]
    with ZipFile(ARCHIVE) as archive:
        for run, (axis, color, marker) in zip(fits_125, series):
            run_label = f"Run {run['run_id']}"
            delay, residual = draw_echo_fit(axis, archive, run, color, marker, run_label)
            c.plot(delay, 1000 * residual, color=color, marker=marker, ms=2.1,
                   lw=0.72, alpha=0.84, label=run_label)

    for axis, letter, heading in [(a, 'A', '125 K, $\\Delta K$ = 0.22 Å$^{-1}$'),
                                  (b, 'B', '125 K, $\\Delta K$ = 0.55 Å$^{-1}$')]:
        title(axis, letter, heading)
        time_axis(axis)
        axis.axvline(12.0, color='#9BA8B4', lw=0.8, ls='--')
        axis.set(ylabel='Polarisation (dimensionless)')
        axis.legend(loc='upper right', handlelength=1.25)

    title(c, 'C', 'Residuals in fitted windows')
    c.axhline(0.0, color=DIM, lw=0.8)
    c.set(xscale='log', xlabel='Spin-echo time (ps)', ylabel=r'Residual ($10^{-3}$ polarisation)',
          xlim=(10, 680), xticks=[12, 30, 100, 300, 600])
    c.xaxis.set_major_formatter(FuncFormatter(lambda value, _index: f'{value:g}'))
    c.xaxis.set_minor_locator(NullLocator())

    title(d, 'D', 'Arrhenius replay')
    markers = ('o', 's')
    for branch, color, marker in zip(channels, COLORS, markers):
        samples = branch['grouped_results']
        x = 1000.0 / np.array([row['temperature_K'] for row in samples])
        rate = np.array([row['alpha_ps_inverse'] for row in samples])
        width = np.array([row['alpha_68pct_half_width'] for row in samples])
        log_rate = np.log(rate * 1000)
        yerr = np.stack([log_rate - np.log((rate - width) * 1000),
                         np.log((rate + width) * 1000) - log_rate])
        fit = branch['arrhenius_regressions'][0]
        fit_x = np.linspace(x.min(), x.max(), 100)
        fit_y = np.log(1000 * fit['alpha0_ps_inverse']) - fit['Ea_meV'] * fit_x / (1000 * K_B_MEV)
        d.errorbar(x, log_rate, yerr=yerr, fmt=marker, color=color, ms=3.5,
                   lw=0.9, capsize=1.7, label=f"{branch['delta_K_nominal_A_inverse']:.2f} Å$^{{-1}}$")
        d.plot(fit_x, fit_y, color=color, lw=1.15, ls='-' if marker == 'o' else '--')
    d.set(xlabel=r'$1000/T$ (K$^{-1}$)', ylabel=r'$\ln(\alpha/\mathrm{ns}^{-1})$')
    d.legend(loc='upper right', handlelength=1.3)

    title(e, 'E', 'Activation energy sensitivity')
    e.axvspan(56, 64, color='#DFE8ED', alpha=0.8, lw=0)
    e.axvline(60, color='#7F8B97', ls='--', lw=0.8)
    level_options = [True, False, True, False]
    weight_options = ['script_inverse_half_width'] * 2 + ['propagated_log_inverse_variance'] * 2
    by_choice = {(r['delta_K_nominal_A_inverse'], r['level_last_five_points']): r for r in replay['arrhenius']}
    choices = []
    for y, (leveled, method) in enumerate(zip(level_options, weight_options)):
        for momentum, color, marker, shift in zip((0.22, 0.55), COLORS, markers, (-0.11, 0.11)):
            row = by_choice[momentum, leveled]
            fit = next(r for r in row['arrhenius_regressions'] if r['weighting'] == method)
            choices.append({'momentum_A_inverse': momentum, 'level_tail': leveled, **fit})
            e.errorbar(fit['Ea_meV'], y + shift, xerr=fit['Ea_regression_SE_meV'],
                       fmt=marker, color=color, lw=1.0, ms=3.8, capsize=1.6)
    e.set(xlabel='Activation energy (meV)', xlim=(54.8, 66), ylim=(3.53, -0.53),
          yticks=range(4), yticklabels=['HW, leveled', 'HW, original', 'IV, leveled', 'IV, original'])

    title(f, 'F', 'Replicates at 0.55 Å$^{-1}$')
    second = channels[1]['grouped_results'][-2:]
    for group in second:
        temp = group['temperature_K']
        for offset, individual in zip((-0.23, 0.23), group['runs']):
            f.scatter(temp + offset, individual['alpha_ps_inverse'] * 1000,
                      s=23, marker='o', facecolors='none', edgecolors=[COLORS[1]], lw=1.0)
        f.errorbar(temp, group['alpha_ps_inverse'] * 1000, yerr=1000 * group['alpha_68pct_half_width'],
                   fmt='D', ms=4, color=NEUTRAL, lw=1.0, capsize=2.4)
    f.plot([], [], 'o', color=COLORS[1], mfc='none', ms=4, label='Individual')
    f.plot([], [], 'D', color=NEUTRAL, ms=4, label='Group mean')
    f.set(xlabel='Temperature (K)', ylabel=r'Rate $alpha$ (ns$^{-1}$)', xlim=(123.6, 131.4), xticks=[125, 130])
    f.legend(loc='upper left', handlelength=1.2)

    fig.savefig(FIGURES / 'fig5-echo-replay.pdf', dpi=DPI)
    plt.close(fig)
    return {'run_fits_125K': fits_125, 'activation_energy_choices': choices,
            'replicate_groups_at_0p55_A_inverse': second}


def load_dosing():
    observations = np.genfromtxt(DOSING, delimiter=',', names=True)
    values = dict.fromkeys([101, 110, 125, 130, 150])
    for temp in values:
        data = observations[observations['nominal_temperature_K'] == temp]
        time = data['time_from_plot_origin_s']
        reflection = data['specular_reflection_over_I0']
        pressure = data['extractor_pressure_mbar']
        assert np.all(np.diff(time) > 0)
        assert np.all(pressure > 0) and np.all(reflection > 0)
        assert np.isclose(reflection[:10].mean(), 1.0, atol=1e-13)
        values[temp] = (time, reflection, pressure)
    assert sum(len(row[0]) for row in values.values()) == len(observations) == 5167
    return values


def dose_figure():
    fig, axes = new_figure()
    a, b, c, d, e, f = axes.ravel()
    traces = load_dosing()
    summaries = []
    for j, (temp, (time, reflection, pressure)) in enumerate(traces.items()):
        color = COLORS[j]
        a.plot(time, reflection, color=color, lw=0.92, label=f'{temp} K')
        b.plot(time, pressure, color=color, lw=0.92)
        d.plot(np.arange(1, 11), 100 * (reflection[:10] - 1), 'o-',
               color=color, ms=2.35, lw=0.65, alpha=0.87)
        e.vlines(j, reflection.min(), reflection[-1], color=color, lw=0.8, alpha=0.75)
        e.plot(j, reflection.min(), 'v', color=color, ms=4.2)
        e.plot(j, reflection[-1], 'o', mec=color, mfc='none', ms=4.8, mew=1.0)
        interval = np.diff(time)
        boxplot = f.boxplot(interval, positions=[j], widths=0.48, whis=(5, 95),
                            showfliers=False, patch_artist=True, manage_ticks=False)
        for box in boxplot['boxes']:
            box.set(facecolor=color, edgecolor=color, alpha=0.25)
        for name in ('medians', 'whiskers', 'caps'):
            for line in boxplot[name]:
                line.set(color=color, lw=0.93)
        summaries.append({'temperature_K': temp, 'observations': len(time),
                          'start_s': float(time[0]), 'end_s': float(time[-1]),
                          'median_interval_s': float(np.median(interval)),
                          'first_ten_reflection_sample_sd': float(reflection[:10].std(ddof=1)),
                          'minimum_reflection': float(reflection.min()), 'final_reflection': float(reflection[-1]),
                          'min_pressure_mbar': float(pressure.min()), 'max_pressure_mbar': float(pressure.max())})

    title(a, 'A', 'Dosing reflectivity')
    a.set(xlabel='Time from archive plot origin (s)', ylabel=r'Specular reflection $I/I_0$',
          xlim=(-90, 3070), ylim=(-0.035, 1.08))
    a.legend(ncol=2, loc='center right', handlelength=1.2, columnspacing=0.8)

    title(b, 'B', 'Extractor pressure')
    b.set(xlabel='Time from archive plot origin (s)', ylabel='Corrected gauge pressure (mbar)',
          xlim=(-90, 3070), yscale='log', ylim=(5.3e-10, 2.6e-8))
    b.yaxis.set_major_locator(FixedLocator([1e-9, 1e-8]))
    b.yaxis.set_minor_locator(NullLocator())

    title(c, 'C', '125 K observation trajectory')
    t, reflectance, pressure = traces[125]
    c.plot(pressure, reflectance, color='#B5C1CB', lw=0.52)
    path = c.scatter(pressure, reflectance, c=t, s=5, cmap='cividis', linewidths=0, rasterized=True)
    bar = fig.colorbar(path, ax=c, fraction=0.055, pad=0.025, ticks=[0, 500, 1000])
    bar.set_label('Time (s)', labelpad=3)
    bar.ax.tick_params(labelsize=7.1, length=2)
    c.set(xlabel='Corrected gauge pressure (mbar)', ylabel=r'$I/I_0$', xscale='log', ylim=(-0.04, 1.08))
    c.xaxis.set_major_locator(FixedLocator([1e-9, 2e-9, 4e-9, 6e-9]))
    c.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value / 1e-9:g}'))
    c.set_xlabel(r'Corrected gauge pressure ($10^{-9}$ mbar)')
    c.xaxis.set_minor_locator(NullLocator())

    title(d, 'D', 'Initial baseline samples')
    d.axhline(0.0, color=DIM, lw=0.8)
    d.set(xlabel='Initial sample index', ylabel=r'$100(I/I_0-1)$ (%)', xticks=[1, 3, 5, 7, 9, 10])

    title(e, 'E', 'Minimum and last observations')
    e.plot([], [], 'v', color=DIM, ls='none', ms=4.2, label='Minimum')
    e.plot([], [], 'o', mec=DIM, mfc='none', ls='none', ms=4.8, label='Last')
    e.set(xlabel='Nominal temperature (K)', ylabel=r'$I/I_0$', yscale='log',
          ylim=(1.2e-6, 2.5), xlim=(-0.48, len(traces) - 0.52),
          xticks=range(len(traces)), xticklabels=list(traces))
    e.yaxis.set_major_locator(FixedLocator([1e-6, 1e-4, 1e-2, 1]))
    e.yaxis.set_minor_locator(NullLocator())
    e.legend(loc='center left', handlelength=1.0)

    title(f, 'F', 'Sampling intervals')
    f.set(xlabel='Temperature (K) and observation count', ylabel='Successive sample interval (s)',
          xticks=range(len(traces)),
          xticklabels=[f"{row['temperature_K']}\n$n$={row['observations']}" for row in summaries],
          xlim=(-0.48, len(traces) - 0.52))
    f.tick_params(axis='x', labelsize=7.8, length=0, pad=4)

    fig.savefig(FIGURES / 'fig6-dosing-replay.pdf', dpi=DPI)
    plt.close(fig)
    return summaries


def main():
    FIGURES.mkdir(exist_ok=True)
    replay = json.loads(REPLAY.read_text(encoding='utf-8'))
    archive_hash = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert archive_hash == replay['archive_sha256']
    echo = echo_figure(replay)
    dose = dose_figure()
    evidence = {
        'material': 'Cryogenic water on Ni(111)-supported monolayer graphene in ultrahigh vacuum.',
        'original_article': 'https://doi.org/10.1038/s41467-021-23226-5',
        'dataset': 'https://doi.org/10.17863/CAM.55076',
        'license': 'CC BY 4.0, except where otherwise indicated by the source repository.',
        'archive_sha256': archive_hash,
        'fig5': {
            'A': '125 K run 10615, nominal momentum transfer 0.22 Å⁻¹. Open markers precede the 12 ps fit cutoff. Solid markers are the included data after averaging the final five points.',
            'B': '125 K runs 10607 and 10621, nominal momentum transfer 0.55 Å⁻¹. Same processing and cutoff as A.',
            'C': 'Residuals in the replay fit windows for the runs shown in A and B.',
            'D': 'Grouped rates from 113, 118, 125 and 130 K with archived last-five-point leveling. Regressions use inverse rate half-width weighting. Log-axis uncertainties transform the endpoints of the rate half-width.',
            'E': 'Each momentum-transfer channel under two tail treatments and two weighting rules. HW is inverse rate half-width weighting. IV is log-rate inverse-variance weighting. Points show regression estimates and standard errors. Gray band marks published 60 ± 4 meV.',
            'F': 'Individual fits and aggregated rates for the two repeat sets at 0.55 Å⁻¹. Whiskers on group means follow the archived half-width and repeat rule, rather than an estimate of between-run dispersion.',
            **echo,
        },
        'fig6': {
            'A': 'Normalised specular reflectivity for all five dosing traces selected by the archive plotting script, on their full archived time ranges.',
            'B': 'Ionisation-corrected extractor gauge pressure for the same five time series, on the same clock. This is an instrument pressure channel.',
            'C': '125 K reflectivity versus its partnered extractor pressure, with elapsed record time encoded by color. This shows the observed path with no fitting.',
            'D': 'First ten corrected-intensity samples used for each baseline, expressed as percentage deviations from that run’s first-ten mean.',
            'E': 'Within-record minimum and final measured reflectivity. Run endpoints occur at different times.',
            'F': 'Positive inter-sample intervals for the five archival records. Boxes show interquartile range, lines median, and whiskers the 5th to 95th percentile. Counts include the full records.',
            'dosing_trace_order': [7, 6, 10, 5, 3],
            'rows': 5167,
            'normalization': 'Intensity corrected for analyser attenuation and divided by the mean of its first ten samples. Clock shifted by −60 s, matching the archive plotting convention.',
            'summaries': dose,
        },
    }
    (MANUSCRIPT / 'experimental-figure-evidence.json').write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved two experimental figures and their panel evidence.')


if __name__ == '__main__':
    main()
