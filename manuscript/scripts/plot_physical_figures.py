"""Rebuild the geometry and forward-control figures from the audited models."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.ticker import FixedLocator, FormatStrFormatter


MANUSCRIPT = Path(__file__).resolve().parents[1]
PROJECT = MANUSCRIPT.parent
FIGURES = MANUSCRIPT / 'figures'
PILOT_PATH = PROJECT / 'results' / 'periodic_coverage_pilot.json'
INVERSE_PATH = PROJECT / 'results' / 'adsorption_inverse_benchmark.json'
COLORS = ['#087A76', '#4B61A6', '#B45236']
INK = '#182E42'
MUTED = '#576C7D'
GRID = '#DDE5EA'


def published_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5,
        'axes.titleweight': 'bold', 'axes.labelsize': 9.8, 'axes.labelcolor': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': MUTED, 'axes.linewidth': 0.7, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 9,
        'ytick.labelsize': 9, 'legend.fontsize': 8.4, 'legend.frameon': False,
        'legend.handlelength': 1.9, 'legend.borderaxespad': 0.15,
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })


def panel(ax, label, description, grid=False):
    ax.set_title(f'{label}  {description}', loc='left', pad=6)
    if grid:
        ax.grid(axis='y', color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def simple_geometry(ax, basis):
    unit_corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    corners = unit_corners @ basis.T
    ax.add_patch(Polygon(corners, facecolor='#F5F8FA', edgecolor=INK, linewidth=1.1, zorder=0))
    xi = np.arange(6) / 6
    u, v = np.meshgrid(xi, xi, indexing='ij')
    centers = np.column_stack([u.ravel(), v.ravel()]) @ basis.T
    ax.scatter(*centers.T, s=5.8, color='#657D8D', alpha=0.85, zorder=2)
    h = float(np.linalg.norm(basis[:, 0]) / len(xi))
    center = basis @ np.array([0.5, 0.5])
    angles = np.arange(6) * np.pi / 3 + np.pi / 6
    vertices = center + h / np.sqrt(3) * np.column_stack([np.cos(angles), np.sin(angles)])
    ax.add_patch(Polygon(vertices, facecolor='#CDEAE6', edgecolor=COLORS[0], linewidth=1.35, zorder=1))
    ax.annotate('Dual control volume', xy=center, xytext=(0.65, 1.04), color=COLORS[0], fontsize=8.6,
                arrowprops={'arrowstyle': '-', 'lw': 0.75, 'color': COLORS[0]}, ha='center')
    for end, position, name in [(basis[:, 0], (0.55, -0.12), r'$\mathbf{a}_1$'),
                                 (basis[:, 1], (0.17, 0.45), r'$\mathbf{a}_2$')]:
        ax.add_patch(FancyArrowPatch((0, 0), end, arrowstyle='-|>', mutation_scale=13,
                                    lw=1.55, color=INK, zorder=4, shrinkA=0, shrinkB=0))
        ax.text(*position, name, fontsize=11, ha='center', va='center')
    ax.text(1.26, 0.39, 'periodic\ncell', ha='center', va='center', color=MUTED, fontsize=8.9)
    ax.set(xlim=(-0.10, 1.58), ylim=(-0.19, 1.14), aspect='equal')
    ax.axis('off')


def coefficients(ax, case_delta):
    u = np.linspace(0, 1, 500)
    mode = np.cos(2 * np.pi * u)
    source = 1 + 0.65 * mode
    ax.plot(u, source, lw=2.05, color=INK, label='Adsorption')
    styles = ['--', ':', '-.']
    for delta, color, style in zip(case_delta, COLORS, styles):
        ax.plot(u, 1 + delta * mode, lw=1.65, ls=style, color=color,
                label=rf'Desorption $\delta={delta:g}$')
    ax.legend(loc='upper center', ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.set(xlabel='Fractional coordinate $u$', ylabel='Coefficient / cell mean', xlim=(0, 1), ylim=(0.24, 2.08))
    ax.set_yticks([0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 1.75])


def response(rate, times):
    return -np.expm1(-rate * times) / rate


def maps(ax, fig, pilot, basis):
    sample = np.linspace(0, 1, 161)
    u, v = np.meshgrid(sample, sample, indexing='ij')
    x = basis[0, 0] * u + basis[0, 1] * v
    y = basis[1, 0] * u + basis[1, 1] * v
    wave_square = float(np.sum(np.asarray(pilot['reciprocal_vector'])**2))
    time = pilot['source_step_duration']
    amplitude = 0.014 * response(1.0 + 0.03 * wave_square, time)
    coverage = 0.018 * response(1.0, time) + amplitude * np.cos(2.0 * np.pi * u)
    scheme = LinearSegmentedColormap.from_list('coverage', ['#E6F4F0', '#61AEA3', '#125655'])
    mappable = ax.pcolormesh(x, y, 100 * coverage, cmap=scheme, shading='auto', rasterized=True)
    outline = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ basis.T
    ax.plot(*outline.T, lw=0.9, color=INK)
    center = basis @ np.array([0, 0.51])
    ax.plot(*center, 'o', mew=1.1, ms=5.8, mfc='white', mec=INK, clip_on=False, zorder=4)
    ax.annotate('registered readout', xy=center, xytext=(0.02, 0.95), color=INK, fontsize=8.3,
                arrowprops={'arrowstyle': '-', 'lw': 0.7, 'color': INK})
    ax.set(aspect='equal', xlim=(-0.06, 1.52), ylim=(-0.015, 1.05), xlabel='$x/L$', ylabel='$y/L$')
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.84, aspect=20, pad=0.015)
    cbar.set_label('Coverage (%)', labelpad=3)
    cbar.set_ticks([1.1, 1.5, 1.9])
    return float(100 * coverage.min()), float(100 * coverage.max())


def periodic_weights(ax, wave_norm):
    u = np.linspace(-0.5, 0.5, 600)
    orders = np.arange(1, 33)
    harmonics = np.cos(2.0 * np.pi * np.outer(orders, u))
    ax.axhline(1, color='#748494', ls='--', lw=1.3, label='Mean readout')
    for width, color in zip([0.10, 0.20, 0.35], COLORS):
        coeffs = np.exp(-0.5 * (wave_norm * orders * width)**2)
        profile = 1.0 + 2.0 * coeffs @ harmonics
        assert abs(np.trapz(profile, u) - 1) < 2e-12
        ax.plot(u, profile, lw=1.7, color=color, label=rf'$\sigma/L={width:.2f}$')
    ax.legend(loc='upper right', handletextpad=0.55)
    ax.set(xlim=(-0.5, 0.5), ylim=(0, 3.68), xlabel='Periodic offset in $u$', ylabel='Normalized readout weight')


def pressure_schedule(ax, schedule):
    stop = 5.0
    for label, name, color, style in [('Calibration', 'calibration_pressure_steps', COLORS[0], '-'),
                                      ('Withheld', 'withheld_pressure_steps', COLORS[2], '--')]:
        time, step = np.asarray(schedule[name], dtype=float).T
        times = np.append(time, stop)
        levels = np.append(step.cumsum(), step.sum())
        levels[np.abs(levels) < 1e-14] = 0
        ax.step(times, levels, where='post', color=color, lw=1.9, ls=style, label=label)
    ax.set(xlim=(0, stop), ylim=(-0.04, 1.42), xlabel='Time (dimensionless)', ylabel='Pressure input (dimensionless)')
    ax.legend(ncol=2, loc='upper right', columnspacing=1.1)


def observation_times(ax, count):
    times = np.linspace(0.06, 5.0, count)
    ax.scatter(times, np.full(count, 1), s=15, color=COLORS[0], marker='o', linewidths=0)
    ax.scatter(times[::2], np.zeros(count // 2), s=15, color=COLORS[0], marker='o', linewidths=0)
    ax.scatter(times[1::2], np.zeros(count // 2), s=17, color=COLORS[2], marker='s', linewidths=0)
    handles = [Line2D([], [], c=COLORS[0], marker='o', lw=0, ms=4.2, label='Mean'),
               Line2D([], [], c=COLORS[2], marker='s', lw=0, ms=4.2, label='Local')]
    ax.legend(handles=handles, loc='upper right', ncol=2, columnspacing=1, handletextpad=0.25)
    ax.set(xlim=(-0.06, 5.12), ylim=(-0.46, 1.68), xlabel='Time (dimensionless)', yticks=[0, 1],
           yticklabels=['Mixed', 'Mean only'])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', left=False)


def build_geometry(pilot, inverse):
    basis = np.asarray(pilot['cell_basis_in_columns'])
    wave_norm = float(np.linalg.norm(pilot['reciprocal_vector']))
    assert np.allclose(basis.T @ np.asarray(pilot['reciprocal_vector']), [2 * np.pi, 0])
    design = inverse['design']
    deltas = list(dict.fromkeys(r['case']['delta'] for r in inverse['runs']))
    fig, axes = plt.subplots(3, 2, figsize=(7.45, 7.5), layout='constrained')
    ax = axes.ravel()
    panel(ax[0], 'A', 'Periodic rhombic cell')
    simple_geometry(ax[0], basis)
    panel(ax[1], 'B', 'Prescribed rate profiles', grid=True)
    coefficients(ax[1], deltas)
    panel(ax[2], 'C', 'Example coverage field')
    bounds = maps(ax[2], fig, pilot, basis)
    panel(ax[3], 'D', 'Spatial observation weights', grid=True)
    periodic_weights(ax[3], wave_norm)
    panel(ax[4], 'E', 'Pressure programs', grid=True)
    pressure_schedule(ax[4], design)
    panel(ax[5], 'F', 'Matched readout counts')
    observation_times(ax[5], design['observations_per_fit'])
    path = FIGURES / 'fig1-observation-geometry.pdf'
    fig.savefig(path, dpi=360, metadata={'Title': 'Geometry, measurements and forcing'})
    plt.close(fig)
    return {'coverage_field_range_pct': bounds, 'rate_profile_deltas': deltas,
            'readouts_per_design': design['observations_per_fit'],
            'calibration_steps': design['calibration_pressure_steps'], 'withheld_steps': design['withheld_pressure_steps']}


def guide_and_markers(ax, grid_sizes, records, summaries, x_axis, guide_factor):
    for values, label, color, marker in zip(records, summaries, COLORS, ['o', 's', '^']):
        ax.plot(grid_sizes, values, marker=marker, ms=4.6, lw=1.65, color=color, label=label)
    root = records[0][0] * guide_factor
    ax.plot(grid_sizes, root * (grid_sizes[0] / grid_sizes)**2, color='#788999', ls='--', lw=1.15,
            label=r'Second order ($N^{-2}$)')
    ax.set(xscale='log', yscale='log', xlabel=x_axis)
    ax.xaxis.set_major_locator(FixedLocator(grid_sizes))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.minorticks_off()


def build_controls(pilot, inverse):
    runs = pilot['results']
    widths = np.asarray([r['footprint_std_over_cell_side'] for r in pilot['sensor_footprint_response']])
    gain = np.asarray([r['mode_gain'] for r in pilot['sensor_footprint_response']])
    wave_norm = float(np.linalg.norm(pilot['reciprocal_vector']))
    assert np.allclose(gain, np.exp(-0.5 * (wave_norm * widths)**2))
    grid = np.asarray(sorted({r['grid'] for r in runs}))
    diffusion = sorted({r['D'] for r in runs})
    labels = [f'$D={d:g}$' for d in diffusion]
    terminal = [next(r for r in runs if r['grid'] == grid[-1] and r['D'] == d) for d in diffusion]
    time = float(pilot['source_step_duration'])
    timeline = np.linspace(0.0, time, 301)
    fig, axes = plt.subplots(3, 2, figsize=(7.45, 7.55), layout='constrained')
    ax = axes.ravel()

    panel(ax[0], 'A', 'Invariant mean uptake', grid=True)
    ax[0].plot(timeline, 100 * 0.018 * response(1.0, timeline), lw=2.0, color=INK, label='Closed form, all $D$')
    terminal_means = [100 * r['end_mean'] for r in terminal]
    ax[0].plot(time, terminal_means[0], marker='o', mfc='white', mec=COLORS[0], ms=5.8,
               ls='none', clip_on=False, label='FV endpoints (coincident)')
    ax[0].set(xlim=(0, time * 1.025), ylim=(0, 1.76), xlabel='Time (dimensionless)', ylabel='Mean coverage (%)')
    ax[0].legend(loc='lower right')

    panel(ax[1], 'B', 'First-mode response', grid=True)
    for diffusivity, r, label, color in zip(diffusion, terminal, labels, COLORS):
        spectral_amplitude = 100 * 0.014 * response(1.0 + diffusivity * wave_norm**2, timeline)
        ax[1].plot(timeline, spectral_amplitude, lw=1.9, color=color, label=label)
        ax[1].plot(time, 100 * r['end_mode_coefficient'], marker='o', ms=4.8, color=color, clip_on=False)
    ax[1].set(xlim=(0, time * 1.025), xlabel='Time (dimensionless)', ylabel='First-mode coefficient (pp)')
    ax[1].legend(loc='lower right')

    panel(ax[2], 'C', 'First-mode blur transfer', grid=True)
    fine_width = np.linspace(0.0, 0.5, 400)
    ax[2].plot(fine_width, np.exp(-0.5 * (wave_norm * fine_width)**2), color=INK, lw=1.9,
               label='Gaussian transfer')
    ax[2].scatter(widths, gain, marker='o', s=20, color=COLORS[0], zorder=3, label='Audited widths')
    ax[2].axvspan(0.345, 0.355, color='#D5EBE6', alpha=0.55, zorder=0)
    ax[2].annotate('4.0% retained', xy=(0.35, gain[np.argmin(abs(widths - 0.35))]), xytext=(0.405, 0.32),
                   arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': 0.8}, color=MUTED, ha='center', fontsize=8.8)
    ax[2].set(xlim=(-0.015, 0.51), ylim=(-0.02, 1.12), xlabel='Gaussian footprint SD / cell side',
              ylabel='Fraction of first mode retained')
    ax[2].legend(loc='upper right')

    panel(ax[3], 'D', 'Full-field convergence', grid=True)
    field_errors = [[100 * r['end_max_field_error'] for r in runs if r['D'] == d] for d in diffusion]
    guide_and_markers(ax[3], grid, field_errors, labels, 'Cells per side $N$', 1.65)
    ax[3].set_ylabel('Maximum field error (pp)')
    ax[3].legend(loc='upper right', ncol=2, columnspacing=0.6, handletextpad=0.4)

    panel(ax[4], 'E', 'Inverse-model forward check', grid=True)
    exact_case_names = ['uniform exchange', 'small cell and weak heterogeneity', 'large cell and stronger heterogeneity']
    inverse_checks = [inverse['checks'][n]['unscaled_max_trace_error_grid_12_24_48'] for n in exact_case_names]
    nominal_scale_to_percent = 100 * inverse['design']['true_source_amplitude']
    trace_errors = (nominal_scale_to_percent * np.asarray(inverse_checks)).tolist()
    short = ['Uniform', 'Weak contrast', 'Stronger contrast']
    guide_and_markers(ax[4], grid, trace_errors, short, 'Finite-volume points $N$', 1.75)
    ax[4].set_ylabel('Maximum trace error (pp)')
    ax[4].legend(loc='upper right', ncol=2, columnspacing=0.5, handletextpad=0.4)

    panel(ax[5], 'F', 'Numerical mean check', grid=True)
    for d, label, color, marker in zip(diffusion, labels, COLORS, ['o', 's', '^']):
        errors = [1e12 * r['mean_trace_error'] for r in runs if r['D'] == d]
        ax[5].plot(grid, errors, color=color, marker=marker, ms=4.8, lw=1.6, label=label)
    ax[5].set(xlabel='Cells per side $N$', ylabel=r'Maximum mean error ($\times 10^{-12}$)',
              xticks=grid, ylim=(0.0, 4.65))
    ax[5].legend(loc='upper right', ncol=3, columnspacing=0.65, handletextpad=0.45)

    fig.savefig(FIGURES / 'fig2-forward-controls.pdf', metadata={'Title': 'Analytical forward controls and numerical checks'})
    plt.close(fig)
    return {'mean_endpoint_percent': terminal_means,
            'first_mode_endpoints_pp': [100 * r['end_mode_coefficient'] for r in terminal],
            'gain_at_0p35': float(gain[np.argmin(abs(widths - 0.35))]),
            'full_field_errors_pp': field_errors, 'trace_errors_pp_nominal_scale': trace_errors,
            'max_pilot_mean_trace_error_fraction': max(r['mean_trace_error'] for r in runs),
            'noiseless_inverse_reference_mean_max_difference_per_unit_source': inverse['checks']['noiseless_uniform_exchange_mean_max_difference']}


def main():
    published_style()
    FIGURES.mkdir(exist_ok=True)
    pilot = json.loads(PILOT_PATH.read_text(encoding='utf-8'))
    inverse = json.loads(INVERSE_PATH.read_text(encoding='utf-8'))
    geometry = build_geometry(pilot, inverse)
    diagnostics = build_controls(pilot, inverse)
    evidence = {
        'sources': [str(PILOT_PATH.relative_to(PROJECT)), str(INVERSE_PATH.relative_to(PROJECT)),
                    'periodic_coverage_pilot.py', 'adsorption_inverse_benchmark.py'],
        'fig1-observation-geometry': {
            'values': geometry,
            'panels': {
                'A': 'Rhombic cell defined by the archived cell basis. Sampling centers and one hexagonal Voronoi control volume illustrate the periodic finite-volume geometry.',
                'B': 'Relative adsorption and desorption coefficients of the inverse fixtures. The source contrast is 0.65 and the exchange contrasts are those declared in the benchmark cases.',
                'C': 'Analytical coverage for the constant-exchange pilot at time 2, D=0.03. The marker gives a locally registered position at fractional u=0. Field is from the documented step response, not experimental data.',
                'D': 'Unit-integral observation weights along the modeled u-coordinate for the three Gaussian sensor widths, together with the uniform mean kernel. The wrapped Gaussian is evaluated by its Fourier series.',
                'E': 'Dimensionless pressure obtained by summing the signed jumps in the archived calibration and withheld validation programs.',
                'F': 'The actual 32 calibration times and alternating masks. Mean only uses 32 pooled readouts and the mixed design uses 16 pooled plus 16 registered local readouts.'}},
        'fig2-forward-controls': {
            'values': diagnostics,
            'panels': {
                'A': 'Exact mean under the pilot pressure step. The three finite-volume endpoints at N=48 are coincident to plotting precision.',
                'B': 'Analytical first cosine-mode coefficients for the three pilot D values. Filled endpoint marks are the audited 48-by-48 finite-volume values.',
                'C': 'Analytical first-mode Gaussian transfer compared with the archived sampled widths. At relative width 0.35 the first mode retains 3.98% of its amplitude.',
                'D': 'Audited maximum full-field endpoint deviations from the pilot analytical solution, expressed in coverage percentage points.',
                'E': 'Maximum across-time deviation in the larger of the mean and local excess forward traces, comparing the inverse finite-volume discretization at each N with 144-point Fourier collocation. Unit-source archive traces are scaled by the nominal 0.018 amplitude and converted to coverage percentage points. These are forward errors, not inverse parameter or held-out forecast errors.',
                'F': 'Audited maximum absolute deviation of the finite-volume mean from the closed-form pilot mean, in units of 10^-12 fraction coverage.'}}}
    (MANUSCRIPT / 'physical-figure-evidence.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'fig1': geometry, 'fig2': diagnostics}, indent=2))


if __name__ == '__main__':
    main()
