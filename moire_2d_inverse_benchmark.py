"""Compare calibrated and miscalibrated readouts on a C6-periodic surface."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import least_squares

from adsorption_inverse_benchmark import (
    B_LIMITS, CALIBRATION, D_LIMITS, NOISE, PREDICT_TIMES, SOURCE_AMPLITUDE,
    SOURCE_CONTRAST, SPATIAL_GAIN, TIMES, VALIDATION, integrated_steps, profile_linear,
)


STAR = ((1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1))
STENCIL = ((1, 0), (0, 1), (1, -1), (-1, 0), (0, -1), (-1, 1))
SIDE = 1.0
TRUE_D = 0.030
TRUE_B = 1.00
DESORPTION_CONTRAST = 0.55
Q_SQUARED = 16 * np.pi**2 / (3 * SIDE**2)
REPEATS = 200
SEED = 8340
REFERENCE_SHELL = 10
FIT_POINTS = 24
ANTINODE = (0.0, 0.0)
OFF_ANTINODE = (0.125, 0.125)
SENSOR_MASK = np.arange(len(TIMES)) % 2 == 1
STARTS = ((0.012, 1.0), (0.085, 1.0))
OPTIMIZER = {
    "method": "trf",
    "jac": "2-point",
    "x_scale": 1.0,
    "loss": "linear",
    "ftol": 1e-8,
    "xtol": 1e-8,
    "gtol": 1e-8,
    "max_nfev": 55,
}


@dataclass(frozen=True)
class Sensor:
    width: float
    position: tuple[float, float]


@dataclass(frozen=True)
class Experiment:
    key: str
    truth: Sensor
    assumed: Sensor


def spatial_pattern(u, v):
    """Equal first-shell amplitudes on the triangular moiré lattice."""
    return (np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)
            + np.cos(2 * np.pi * (u + v))) / 3


def orbit(mode, modulo=None):
    """Orbit under 60-degree reciprocal rotation and reflection."""
    related = set()
    h, k = mode
    for _ in range(6):
        related.update(((h, k), (k, h)))
        h, k = h - k, h
    if modulo is not None:
        related = {(h % modulo, k % modulo) for h, k in related}
    return tuple(sorted(related))


def squared_norm(h, k):
    return h * h + k * k - h * k


class SpatialDiscretization:
    """Symmetry-reduced 2D operators, with unit-norm reciprocal orbit sums."""

    def __init__(self, *, shell=None, grid=None):
        if (shell is None) == (grid is None):
            raise ValueError("Choose a Fourier shell cutoff or a periodic FV grid.")
        self.grid = grid
        if shell is not None:
            indices = {(h, k) for h in range(-shell, shell + 1) for k in range(-shell, shell + 1)
                       if abs(h - k) <= shell}
        else:
            indices = {(h, k) for h in range(grid) for k in range(grid)}
        shells = {orbit(mode, grid) for mode in indices}
        origin = ((0, 0),)
        self.orbits = (origin, *sorted(shells - {origin}))
        location = {mode: i for i, group in enumerate(self.orbits) for mode in group}
        assert len(location) == len(indices)
        multiplication = np.zeros((len(self.orbits), len(self.orbits)))
        sizes = np.sqrt([len(group) for group in self.orbits])
        for i, group in enumerate(self.orbits):
            for h, k in group:
                for dh, dk in STAR:
                    shifted = (h + dh, k + dk)
                    if grid is not None:
                        shifted = (shifted[0] % grid, shifted[1] % grid)
                    j = location.get(shifted)
                    if j is not None:
                        multiplication[i, j] += 1
        self.multiplication = multiplication / (6 * np.outer(sizes, sizes))
        assert np.allclose(self.multiplication, self.multiplication.T, atol=1e-15, rtol=0)
        self.source = SOURCE_CONTRAST * self.multiplication[:, 0]
        self.source[0] += 1
        self.diffusion = np.asarray([self.decay(*group[0]) for group in self.orbits])
        assert all(np.allclose([self.decay(*mode) for mode in group], val, atol=1e-12, rtol=5e-14)
                   for group, val in zip(self.orbits, self.diffusion))
        self.exchange = np.eye(len(self.orbits)) + DESORPTION_CONTRAST * self.multiplication

    def decay(self, h, k):
        if self.grid is None:
            return Q_SQUARED * squared_norm(h, k)
        alpha, beta = np.array([h, k]) * (2 * np.pi / self.grid)
        spacing = SIDE / self.grid
        return 4 * (3 - np.cos(alpha) - np.cos(beta) - np.cos(alpha - beta)) / (3 * spacing**2)

    def readout(self, sensor):
        """Average with a normalized wrapped Gaussian in physical coordinates."""
        u0, v0 = sensor.position
        factor = 0.5 * Q_SQUARED * (sensor.width * SIDE)**2
        grid = self.grid
        offsets = np.arange(-2, 2) * grid if grid is not None else np.array([0])
        aliases = np.array([(h, k) for h in offsets for k in offsets])
        weights = []
        for group in self.orbits:
            modes = (np.asarray(group)[:, None, :] + aliases).reshape(-1, 2)
            h, k = modes.T
            gain = np.exp(-factor * squared_norm(h, k))
            phase = np.cos(2 * np.pi * (h * u0 + k * v0))
            weights.append(np.dot(gain, phase) / np.sqrt(len(group)))
        weights = np.asarray(weights) / weights[0]
        weights[0] = 0
        return weights

    def response(self, diffusivity, b, weights, times, pressure):
        decay = b * self.exchange + diffusivity * np.diag(self.diffusion)
        rates, modes = eigh(decay, check_finite=False)
        response = integrated_steps(rates, times, pressure) * (modes.T @ self.source)
        return response @ modes[0, :], response @ (modes.T @ weights)


def readout_statistics(values):
    quantiles = np.quantile(values, [0.25, 0.5, 0.75])
    return {"q25": float(quantiles[0]), "median": float(quantiles[1]), "q75": float(quantiles[2])}


def fit_readouts(model, readout, measurements):
    def residual(theta, return_weights=False):
        d, b = np.exp(theta)
        mean, contrast = model.response(d, b, readout, TIMES, CALIBRATION)
        estimate, nuisance = profile_linear(mean, contrast, SENSOR_MASK, measurements)
        return nuisance if return_weights else (estimate - measurements) / NOISE

    bounds = np.log([[D_LIMITS[0], B_LIMITS[0]], [D_LIMITS[1], B_LIMITS[1]]])
    fits = [least_squares(residual, np.log(start), bounds=bounds, **OPTIMIZER) for start in STARTS]
    converged = [fit for fit in fits if fit.success]
    if not converged:
        raise RuntimeError(f"Neither starting value converged: {[fit.message for fit in fits]}")
    best = min(converged, key=lambda fit: fit.cost)
    d, b = np.exp(best.x)
    a, beta = residual(best.x, return_weights=True)
    forecast_mean, forecast_excess = model.response(d, b, readout, PREDICT_TIMES, VALIDATION)
    return {
        "D_fit": float(d), "b_fit": float(b), "A_fit": float(a), "beta_fit": float(beta),
        "objective": float(2 * best.cost), "starts_converged": len(converged),
    }, a * forecast_mean + beta * forecast_excess


def summarize(experiment, runs):
    d_ratio = np.asarray([row["D_fit"] / TRUE_D for row in runs])
    log_d = np.log([row["D_fit"] for row in runs])
    hits = np.any(np.abs(log_d[:, None] - np.log(D_LIMITS)) < 0.01, axis=1)
    return {
        "id": experiment.key,
        "true_width_sigma_over_L": experiment.truth.width,
        "fit_width_sigma_over_L": experiment.assumed.width,
        "true_position": experiment.truth.position,
        "fit_position": experiment.assumed.position,
        "relative_D_error_percent": readout_statistics(100 * (d_ratio - 1)),
        "absolute_relative_D_error_percent": readout_statistics(100 * abs(d_ratio - 1)),
        "D_bound_hits": int(hits.sum()),
        "D_bound_hit_fraction": float(hits.mean()),
        "beta_fit_over_true_percent": readout_statistics(
            [100 * row["beta_fit"] / (SOURCE_AMPLITUDE * SPATIAL_GAIN) for row in runs]),
        "forecast_rmse_coverage_percentage_points": readout_statistics(
            [100 * row["holdout_rmse"] for row in runs]),
    }


def direct_grid_check(grid, sensor):
    """Independently integrate shared periodic FV faces in physical space."""
    u, v = np.meshgrid(np.arange(grid) / grid, np.arange(grid) / grid, indexing="ij")
    phi = spatial_pattern(u, v)
    b_grid = TRUE_B * (1 + DESORPTION_CONTRAST * phi)
    source = 1 + SOURCE_CONTRAST * phi
    h = SIDE / grid
    balance_errors = []

    def rhs(_, state):
        field = state.reshape(grid, grid)
        laplace = sum(np.roll(field, shift, axis=(0, 1)) - field for shift in STENCIL)
        exchange = pressure * source - b_grid * field
        derivative = 2 * TRUE_D / (3 * h**2) * laplace + exchange
        balance_errors.append(abs(np.mean(derivative) - np.mean(exchange)))
        return derivative.ravel()

    coordinates = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
    weights = np.zeros_like(phi)
    for i, j in coordinates:
        x, y = u - sensor.position[0] + i, v - sensor.position[1] + j
        weights += np.exp(-(x*x + y*y + x*y) / (2 * sensor.width**2))
    weights = (weights / weights.sum()).ravel()
    actual = np.empty((len(TIMES), 2))
    state = np.zeros(grid * grid)
    final_times = [step[0] for step in CALIBRATION[1:]] + [TIMES[-1]]
    pressure = 0
    for (left, jump), right in zip(CALIBRATION, final_times):
        pressure += jump
        selected = (TIMES > left) & (TIMES <= right)
        evaluation = TIMES[selected]
        solve_times = np.unique(np.append(evaluation, right))
        solved = solve_ivp(rhs, (left, right), state, method="DOP853", t_eval=solve_times,
                           rtol=5e-11, atol=5e-13)
        if not solved.success:
            raise RuntimeError(solved.message)
        fields = solved.y[:, :len(evaluation)]
        actual[selected, 0] = fields.mean(axis=0)
        actual[selected, 1] = weights @ fields - actual[selected, 0]
        state = solved.y[:, -1]
    return actual.T, max(balance_errors)


def verify_models(reference, fit_model):
    sensor = Sensor(0.10, OFF_ANTINODE)
    truth = reference.response(TRUE_D, TRUE_B, reference.readout(sensor), TIMES, CALIBRATION)
    refined = SpatialDiscretization(shell=REFERENCE_SHELL + 2)
    more_modes = refined.response(TRUE_D, TRUE_B, refined.readout(sensor), TIMES, CALIBRATION)
    ref_difference = np.max(np.abs(np.subtract(truth, more_modes)))
    assert ref_difference < 5e-10
    errors = {}
    for points in (12, 24, 48):
        model = fit_model if points == FIT_POINTS else SpatialDiscretization(grid=points)
        approximation = model.response(TRUE_D, TRUE_B, model.readout(sensor), TIMES, CALIBRATION)
        errors[str(points)] = float(np.max(np.abs(np.subtract(approximation, truth))))
        if points == 12:
            direct, max_balance_error = direct_grid_check(points, sensor)
            direct_error = np.max(np.abs(np.subtract(approximation, direct)))
            assert direct_error < 2e-10 and max_balance_error < 5e-14
    assert errors["24"] < 0.30 * errors["12"] and errors["48"] < 0.30 * errors["24"]
    # The projected solution contains higher shells generated by heterogeneous exchange.
    rates, modes = eigh(TRUE_B * reference.exchange + TRUE_D * np.diag(reference.diffusion))
    coefficients = (integrated_steps(rates, TIMES, CALIBRATION) * (modes.T @ reference.source)) @ modes.T
    higher = reference.diffusion > 1.5 * Q_SQUARED
    higher_shell = float(np.max(np.linalg.norm(coefficients[:, higher], axis=1)))
    assert higher_shell > 1e-4
    return {
        "truth_10_to_12_shell_max_abs_trace_difference": float(ref_difference),
        "fit_12_24_48_grid_unit_source_trace_deviation": errors,
        "explicit_grid_12_vs_symmetry_reduction_max_trace_difference": float(direct_error),
        "explicit_grid_open_surface_balance_max_error": float(max_balance_error),
        "maximum_higher_shell_coefficient_l2_norm": higher_shell,
    }


def run():
    reference = SpatialDiscretization(shell=REFERENCE_SHELL)
    fit_model = SpatialDiscretization(grid=FIT_POINTS)
    checks = verify_models(reference, fit_model)
    narrow = Sensor(0.10, ANTINODE)
    medium = Sensor(0.20, ANTINODE)
    broad = Sensor(0.35, ANTINODE)
    shifted = Sensor(0.10, OFF_ANTINODE)
    widened = Sensor(0.15, ANTINODE)
    experiments = [
        Experiment("narrow_centered", narrow, narrow),
        Experiment("medium_centered", medium, medium),
        Experiment("broad_centered", broad, broad),
        Experiment("off_center_calibrated", shifted, shifted),
        Experiment("off_center_assumed_centered", shifted, narrow),
        Experiment("width_0.15_calibrated", widened, widened),
        Experiment("width_0.15_assumed_0.10", widened, narrow),
    ]
    rng = np.random.default_rng(SEED)
    noise = rng.normal(0, NOISE, (REPEATS, len(TIMES)))
    summaries, runs = [], {}
    for experiment in experiments:
        truth_readout = reference.readout(experiment.truth)
        fit_readout = fit_model.readout(experiment.assumed)
        mean, excess = reference.response(TRUE_D, TRUE_B, truth_readout, TIMES, CALIBRATION)
        truth = SOURCE_AMPLITUDE * (mean + SPATIAL_GAIN * SENSOR_MASK * excess)
        pred_mean, pred_excess = reference.response(
            TRUE_D, TRUE_B, truth_readout, PREDICT_TIMES, VALIDATION)
        forecast = SOURCE_AMPLITUDE * (pred_mean + SPATIAL_GAIN * pred_excess)
        trials = []
        for perturbation in noise:
            fitted, prediction = fit_readouts(fit_model, fit_readout, truth + perturbation)
            fitted["holdout_rmse"] = float(np.sqrt(np.mean((forecast - prediction)**2)))
            trials.append(fitted)
        runs[experiment.key] = trials
        summaries.append(summarize(experiment, trials))
    result = {
        "model": {
            "phi": "mean of cos(2*pi*u), cos(2*pi*v), cos(2*pi*(u+v))",
            "D": TRUE_D, "b": TRUE_B, "side": SIDE, "rho": SOURCE_CONTRAST,
            "delta": DESORPTION_CONTRAST, "A": SOURCE_AMPLITUDE, "gain": SPATIAL_GAIN,
            "first_shell_q_squared": Q_SQUARED,
        },
        "design": {
            "repeats": REPEATS, "seed": SEED, "noise_sd": NOISE,
            "mixed_observations": len(TIMES), "local_observations": int(SENSOR_MASK.sum()),
            "truth_hex_cutoff": REFERENCE_SHELL, "truth_orbits": len(reference.orbits),
            "fit_grid_per_axis": FIT_POINTS, "fit_orbits": len(fit_model.orbits),
            "calibration_pressure_steps": CALIBRATION, "withheld_pressure_steps": VALIDATION,
            "D_bounds": D_LIMITS, "b_bounds": B_LIMITS, "optimization_starts": STARTS,
            "optimization_options": OPTIMIZER,
        },
        "verification": checks,
        "summary": summaries,
        "trials": runs,
    }
    destination = Path(__file__).resolve().parent / "results" / "moire_2d_inverse_benchmark.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    results = run()
    print(json.dumps({key: results[key] for key in ("design", "verification", "summary")}, indent=2))
