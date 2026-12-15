"""Synthetic dilute adsorption control on a triangular periodic lattice.

All quantities use representative nondimensional units. This is a check of a
finite-volume discretization and an observation operator. It does not assign
kinetics or sensor characteristics to a particular graphene device.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


SIDE = 1.0
DESORPTION = 1.0
UNIFORM_SOURCE = 0.018
MODULATED_SOURCE = 0.014
CELL_BASIS = SIDE * np.array([[1.0, 0.5], [0.0, np.sqrt(3.0) / 2.0]])
RECIPROCAL_VECTOR = np.linalg.solve(CELL_BASIS.T, np.array([2.0 * np.pi, 0.0]))
WAVENUMBER = np.linalg.norm(RECIPROCAL_VECTOR)
TIMES = np.linspace(0.0, 2.0, 41)


def triangular_laplacian(values, cell_width):
    """Symmetric face fluxes on the triangular centers' hexagonal dual."""
    neighbors = (
        np.roll(values, 1, axis=0) + np.roll(values, -1, axis=0)
        + np.roll(values, 1, axis=1) + np.roll(values, -1, axis=1)
        + np.roll(values, (1, -1), axis=(0, 1))
        + np.roll(values, (-1, 1), axis=(0, 1))
    )
    return (2.0 / (3.0 * cell_width**2)) * (neighbors - 6.0 * values)


def response(rate, time):
    """Unit constant input and zero initial coverage."""
    return -np.expm1(-rate * time) / rate


def reference_field(mode, diffusivity, time):
    rate = DESORPTION + diffusivity * WAVENUMBER**2
    mean = UNIFORM_SOURCE * response(DESORPTION, time)
    amplitude = MODULATED_SOURCE * response(rate, time)
    return mean + amplitude * mode


def simulate(points_per_side, diffusivity):
    # If x = CELL_BASIS @ [u, v], then G·x = 2πu for this reciprocal vector.
    # The physical modulation wavelength is distinct from the side length.
    coordinate = np.arange(points_per_side) / points_per_side
    mode = np.broadcast_to(np.cos(2.0 * np.pi * coordinate[:, None]),
                           (points_per_side, points_per_side))
    pressure_step_source = UNIFORM_SOURCE + MODULATED_SOURCE * mode
    spacing = SIDE / points_per_side

    def evolution(_time, state):
        coverage = state.reshape(mode.shape)
        diffusion = diffusivity * triangular_laplacian(coverage, spacing)
        return (diffusion + pressure_step_source - DESORPTION * coverage).ravel()

    result = solve_ivp(evolution, (0.0, TIMES[-1]), np.zeros(mode.size), t_eval=TIMES,
                       rtol=2e-9, atol=2e-12)
    if not result.success:
        raise RuntimeError(result.message)
    coverage = result.y.T.reshape((-1, *mode.shape))
    field = coverage[-1]
    error = np.max(np.abs(field - reference_field(mode, diffusivity, TIMES[-1])))
    mean_trace = coverage.mean(axis=(1, 2))
    expected_mean = UNIFORM_SOURCE * response(DESORPTION, TIMES)
    mode_coefficient = 2.0 * np.mean(field * mode)
    divergence = triangular_laplacian(field, spacing)
    return {
        'grid': points_per_side,
        'D': diffusivity,
        'end_mean': float(mean_trace[-1]),
        'end_mode_coefficient': float(mode_coefficient),
        'end_max_field_error': float(error),
        'mean_trace_error': float(np.max(np.abs(mean_trace - expected_mean))),
        'final_mean_discrete_laplacian': float(divergence.mean()),
        'minimum_coverage': float(coverage.min()),
        'maximum_coverage': float(coverage.max()),
    }


def run():
    diffusivities = [0.005, 0.03, 0.15]
    rows = [simulate(grid, diffusivity) for grid in (12, 24, 48) for diffusivity in diffusivities]
    convergence = [
        float(np.log2(rows[i]['end_max_field_error'] / rows[i + 3]['end_max_field_error']))
        for i in range(6)
    ]
    end_modes = {row['D']: row['end_mode_coefficient'] for row in rows if row['grid'] == 48}
    ideal_mode_separation = end_modes[diffusivities[0]] - end_modes[diffusivities[-1]]
    widths = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    sensor = []
    for width in widths:
        gain = float(np.exp(-0.5 * (WAVENUMBER * width * SIDE)**2))
        sensor.append({'footprint_std_over_cell_side': width,
                       'mode_gain': gain,
                       'end_mode_separation_coverage_fraction': gain * ideal_mode_separation})
    assert min(convergence) > 1.9
    assert max(row['mean_trace_error'] for row in rows) < 2e-10
    assert max(abs(row['final_mean_discrete_laplacian']) for row in rows) < 1e-10
    assert max(row['maximum_coverage'] for row in rows) < 0.04
    result = {
        'scope': 'Synthetic constant-desorption periodic control. All length, time, D and source coefficients are nondimensional.',
        'cell_basis_in_columns': CELL_BASIS.tolist(),
        'reciprocal_vector': RECIPROCAL_VECTOR.tolist(),
        'equation': 'dc/dt = D Laplacian(c) + 0.018 + 0.014 cos(2 pi u) - c for t >= 0',
        'source_step_duration': float(TIMES[-1]),
        'results': rows,
        'grid_refinement_orders': convergence,
        'sensor_footprint_response': sensor,
    }
    out = Path(__file__).parent / 'results' / 'periodic_coverage_pilot.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    checked = run()
    print('Refinement orders:', [round(x, 3) for x in checked['grid_refinement_orders']])
    print('Maximum mean-trace error:', max(x['mean_trace_error'] for x in checked['results']))
    print('Sensor footprint response:', checked['sensor_footprint_response'])
