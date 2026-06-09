"""Simulation for distribution-valued causal contrast partial identification.

This implements the no-covariate DGP 2 described in the prompt:
random Gaussian means, random lognormal scales, binary treatment, fixed
policies pi=1 and pi0=0, and an empirical/IPW optimal-transport lower bound
computed on a quantile grid.

Dependency for the estimator:
    pip install pot

Example smoke run:
    python simulation_dgp2_ot.py --n-list 200,500 --j-list 20 --repeat 3

Default run uses the requested grid and repeat=200. Exact OT with n=5000 can
be expensive, so use smaller CLI settings while iterating.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm


@dataclass(frozen=True)
class DGP2Params:
    """Scalar parameters for the random mean/random scale DGP."""

    mu1: float = 0.5
    mu0: float = 0.0
    tau1: float = 1.2
    tau0: float = 1.0
    eta1: float = 0.1
    eta0: float = -0.1
    lambda1: float = 0.35
    lambda0: float = 0.25


REPORT_COLUMNS = [
    "n",
    "J",
    "rho_M",
    "rho_S",
    "theta_true",
    "theta_L_true",
    "theta_J_true",
    "theta_J_L_true",
    "theta_hat_mean",
    "theta_hat_sd",
    "bias_to_theta_J_L",
    "rmse_to_theta_J_L",
    "partial_id_gap",
    "grid_gap",
]


def make_grid(J: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return midpoint probability grid, normal quantiles, and kappa_J."""

    if J <= 0:
        raise ValueError("J must be positive.")
    t_grid = (np.arange(J, dtype=float) + 0.5) / J
    z_grid = norm.ppf(t_grid)
    kappa_J = float(np.mean(z_grid**2))
    return t_grid, z_grid, kappa_J


def _validate_common_inputs(n: int, p: float, rho_M: float, rho_S: float) -> None:
    if n <= 0:
        raise ValueError("n must be positive.")
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1.")
    if not -1.0 <= rho_M <= 1.0:
        raise ValueError("rho_M must be in [-1, 1].")
    if not -1.0 <= rho_S <= 1.0:
        raise ValueError("rho_S must be in [-1, 1].")


def _correlated_standard_normals(
    n: int,
    rho: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two standard-normal vectors with target correlation rho."""

    z1 = rng.standard_normal(n)
    z_noise = rng.standard_normal(n)
    z0 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z_noise
    return z1, z0


def simulate_dgp2(
    n: int,
    J: int,
    p: float = 0.5,
    rho_M: float = 1.0,
    rho_S: float = 1.0,
    params: DGP2Params | None = None,
    rng: np.random.Generator | None = None,
    return_latent: bool = False,
) -> dict[str, np.ndarray | float]:
    """Simulate observed quantile vectors from DGP 2.

    Returns a dictionary with observed treatment A, observed quantile matrix Q,
    the quantile grid, and optionally the full latent potential outcomes.
    """

    _validate_common_inputs(n=n, p=p, rho_M=rho_M, rho_S=rho_S)
    params = params or DGP2Params()
    rng = rng or np.random.default_rng()
    t_grid, z_grid, kappa_J = make_grid(J)

    z_m1, z_m0 = _correlated_standard_normals(n=n, rho=rho_M, rng=rng)
    M1 = params.mu1 + params.tau1 * z_m1
    M0 = params.mu0 + params.tau0 * z_m0

    z_b1, z_b0 = _correlated_standard_normals(n=n, rho=rho_S, rng=rng)
    B1 = params.eta1 + params.lambda1 * z_b1
    B0 = params.eta0 + params.lambda0 * z_b0
    S1 = np.exp(B1)
    S0 = np.exp(B0)

    A = rng.binomial(n=1, p=p, size=n).astype(int)
    M_obs = np.where(A == 1, M1, M0)
    S_obs = np.where(A == 1, S1, S0)
    Q = M_obs[:, None] + S_obs[:, None] * z_grid[None, :]

    data: dict[str, np.ndarray | float] = {
        "A": A,
        "Q": Q,
        "t_grid": t_grid,
        "z_grid": z_grid,
        "kappa_J": kappa_J,
    }
    if return_latent:
        data.update({"M1": M1, "M0": M0, "S1": S1, "S0": S0})
    return data


def true_targets_dgp2(
    J: int,
    rho_M: float = 1.0,
    rho_S: float = 1.0,
    params: DGP2Params | None = None,
) -> dict[str, float]:
    """Compute closed-form true and lower-bound targets for DGP 2."""

    if not -1.0 <= rho_M <= 1.0:
        raise ValueError("rho_M must be in [-1, 1].")
    if not -1.0 <= rho_S <= 1.0:
        raise ValueError("rho_S must be in [-1, 1].")
    params = params or DGP2Params()
    _, _, kappa_J = make_grid(J)

    mean_sq = (
        (params.mu1 - params.mu0) ** 2
        + params.tau1**2
        + params.tau0**2
        - 2.0 * rho_M * params.tau1 * params.tau0
    )
    mean_w2 = (params.mu1 - params.mu0) ** 2 + (params.tau1 - params.tau0) ** 2

    scale_second_1 = np.exp(2.0 * params.eta1 + 2.0 * params.lambda1**2)
    scale_second_0 = np.exp(2.0 * params.eta0 + 2.0 * params.lambda0**2)
    scale_cross_true = np.exp(
        params.eta1
        + params.eta0
        + 0.5
        * (
            params.lambda1**2
            + params.lambda0**2
            + 2.0 * rho_S * params.lambda1 * params.lambda0
        )
    )
    scale_cross_optimal = np.exp(
        params.eta1
        + params.eta0
        + 0.5 * (params.lambda1 + params.lambda0) ** 2
    )

    scale_sq = scale_second_1 + scale_second_0 - 2.0 * scale_cross_true
    scale_w2 = scale_second_1 + scale_second_0 - 2.0 * scale_cross_optimal

    theta_true = mean_sq + scale_sq
    theta_L_true = mean_w2 + scale_w2
    theta_J_true = mean_sq + kappa_J * scale_sq
    theta_J_L_true = mean_w2 + kappa_J * scale_w2

    return {
        "kappa_J": float(kappa_J),
        "mean_sq": float(mean_sq),
        "mean_w2": float(mean_w2),
        "scale_sq": float(scale_sq),
        "scale_w2": float(scale_w2),
        "theta_true": float(theta_true),
        "theta_L_true": float(theta_L_true),
        "theta_J_true": float(theta_J_true),
        "theta_J_L_true": float(theta_J_L_true),
    }


def _load_ot_module():
    try:
        import ot
    except ImportError as exc:
        raise ImportError(
            "POT is required for the OT estimator. Install it with: pip install pot"
        ) from exc
    return ot


def estimate_ot_lower_bound(
    A: np.ndarray,
    Q: np.ndarray,
    p: float,
    num_iter_max: int = 1_000_000,
) -> float:
    """Estimate quantile-grid empirical/IPW OT lower bound using POT."""

    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1.")
    if A.ndim != 1:
        raise ValueError("A must be a one-dimensional array.")
    if Q.ndim != 2:
        raise ValueError("Q must be a two-dimensional array.")
    if Q.shape[0] != A.shape[0]:
        raise ValueError("A and Q must have the same number of rows.")

    ot = _load_ot_module()

    Q1 = np.asarray(Q[A == 1], dtype=np.float64)
    Q0 = np.asarray(Q[A == 0], dtype=np.float64)
    if Q1.shape[0] == 0 or Q0.shape[0] == 0:
        raise ValueError("Both treatment arms must have at least one observation.")

    w1 = np.full(Q1.shape[0], 1.0 / p, dtype=np.float64)
    w0 = np.full(Q0.shape[0], 1.0 / (1.0 - p), dtype=np.float64)
    w1 /= w1.sum()
    w0 /= w0.sum()

    C = cdist(Q1, Q0, metric="sqeuclidean") / Q.shape[1]
    return float(ot.emd2(w1, w0, np.asarray(C, dtype=np.float64), numItermax=num_iter_max))


def _validate_targets(targets: dict[str, float], tolerance: float = 1e-10) -> None:
    if targets["theta_J_L_true"] - targets["theta_J_true"] > tolerance:
        raise AssertionError("Validity failed: theta_J_L_true > theta_J_true.")
    if targets["theta_L_true"] - targets["theta_true"] > tolerance:
        raise AssertionError("Validity failed: theta_L_true > theta_true.")


def run_experiment(
    n_list: Iterable[int] = (500, 1000, 2000, 5000),
    J_list: Iterable[int] = (20, 50, 100),
    rho_M_list: Iterable[float] = (1.0, 0.5, 0.0, -0.5),
    rho_S_list: Iterable[float] = (1.0, 0.5, 0.0),
    repeat: int = 200,
    p: float = 0.5,
    params: DGP2Params | None = None,
    seed: int = 20260609,
    num_iter_max: int = 1_000_000,
    verbose: bool = False,
) -> pd.DataFrame:
    """Run the full simulation grid and return one row per setting."""

    if repeat <= 0:
        raise ValueError("repeat must be positive.")
    params = params or DGP2Params()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []

    n_values = list(n_list)
    J_values = list(J_list)
    rho_M_values = list(rho_M_list)
    rho_S_values = list(rho_S_list)
    total_settings = len(n_values) * len(J_values) * len(rho_M_values) * len(rho_S_values)
    setting_index = 0

    for n in n_values:
        for J in J_values:
            for rho_M in rho_M_values:
                for rho_S in rho_S_values:
                    setting_index += 1
                    targets = true_targets_dgp2(
                        J=J,
                        rho_M=rho_M,
                        rho_S=rho_S,
                        params=params,
                    )
                    _validate_targets(targets)

                    estimates = np.empty(repeat, dtype=float)
                    for r in range(repeat):
                        data = simulate_dgp2(
                            n=n,
                            J=J,
                            p=p,
                            rho_M=rho_M,
                            rho_S=rho_S,
                            params=params,
                            rng=rng,
                        )
                        estimates[r] = estimate_ot_lower_bound(
                            A=np.asarray(data["A"]),
                            Q=np.asarray(data["Q"]),
                            p=p,
                            num_iter_max=num_iter_max,
                        )

                    theta_J_L_true = targets["theta_J_L_true"]
                    theta_hat_mean = float(np.mean(estimates))
                    theta_hat_sd = float(np.std(estimates, ddof=1)) if repeat > 1 else 0.0

                    rows.append(
                        {
                            "n": int(n),
                            "J": int(J),
                            "rho_M": float(rho_M),
                            "rho_S": float(rho_S),
                            "theta_true": targets["theta_true"],
                            "theta_L_true": targets["theta_L_true"],
                            "theta_J_true": targets["theta_J_true"],
                            "theta_J_L_true": theta_J_L_true,
                            "theta_hat_mean": theta_hat_mean,
                            "theta_hat_sd": theta_hat_sd,
                            "bias_to_theta_J_L": theta_hat_mean - theta_J_L_true,
                            "rmse_to_theta_J_L": float(
                                np.sqrt(np.mean((estimates - theta_J_L_true) ** 2))
                            ),
                            "partial_id_gap": targets["theta_true"]
                            - targets["theta_L_true"],
                            "grid_gap": targets["theta_L_true"]
                            - targets["theta_J_L_true"],
                        }
                    )

                    if verbose:
                        print(
                            f"Finished setting {setting_index}/{total_settings}: "
                            f"n={n}, J={J}, rho_M={rho_M}, rho_S={rho_S}"
                        )

    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _format_bool(value: bool) -> str:
    return "yes" if value else "no"


def print_compact_summary(df: pd.DataFrame) -> None:
    """Print compact validity, convergence, and sharpness summaries."""

    validity = pd.DataFrame(
        [
            {
                "theta_J_L_true <= theta_J_true": _format_bool(
                    bool((df["theta_J_L_true"] <= df["theta_J_true"] + 1e-10).all())
                ),
                "theta_L_true <= theta_true": _format_bool(
                    bool((df["theta_L_true"] <= df["theta_true"] + 1e-10).all())
                ),
                "sharp_gap_at_rho_1_1": float(
                    df.loc[
                        np.isclose(df["rho_M"], 1.0) & np.isclose(df["rho_S"], 1.0),
                        "partial_id_gap",
                    ].abs().max()
                ),
            }
        ]
    )

    convergence = (
        df.assign(abs_bias_to_theta_J_L=df["bias_to_theta_J_L"].abs())
        .groupby(["n", "J"], as_index=False)
        .agg(
            mean_abs_bias=("abs_bias_to_theta_J_L", "mean"),
            mean_rmse=("rmse_to_theta_J_L", "mean"),
            mean_hat_sd=("theta_hat_sd", "mean"),
        )
        .sort_values(["J", "n"])
    )

    sharpness = (
        df[["rho_M", "rho_S", "partial_id_gap"]]
        .drop_duplicates()
        .sort_values(["rho_S", "rho_M"], ascending=[False, False])
    )

    print("\nValidity checks")
    print(validity.to_string(index=False))
    print("\nConvergence summary by n and J")
    print(convergence.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nSharpness summary by latent correlations")
    print(sharpness.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DGP 2 quantile-grid/IPW OT lower-bound simulation."
    )
    parser.add_argument("--output", default="simulation_dgp2_ot_results.csv")
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--n-list", default="500,1000,2000,5000")
    parser.add_argument("--j-list", default="20,50,100")
    parser.add_argument("--rho-m-list", default="1.0,0.5,0.0,-0.5")
    parser.add_argument("--rho-s-list", default="1.0,0.5,0.0")
    parser.add_argument("--p", type=float, default=0.5)
    parser.add_argument("--num-iter-max", type=int, default=1_000_000)
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--mu1", type=float, default=DGP2Params.mu1)
    parser.add_argument("--mu0", type=float, default=DGP2Params.mu0)
    parser.add_argument("--tau1", type=float, default=DGP2Params.tau1)
    parser.add_argument("--tau0", type=float, default=DGP2Params.tau0)
    parser.add_argument("--eta1", type=float, default=DGP2Params.eta1)
    parser.add_argument("--eta0", type=float, default=DGP2Params.eta0)
    parser.add_argument("--lambda1", type=float, default=DGP2Params.lambda1)
    parser.add_argument("--lambda0", type=float, default=DGP2Params.lambda0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    params = DGP2Params(
        mu1=args.mu1,
        mu0=args.mu0,
        tau1=args.tau1,
        tau0=args.tau0,
        eta1=args.eta1,
        eta0=args.eta0,
        lambda1=args.lambda1,
        lambda0=args.lambda0,
    )

    df = run_experiment(
        n_list=_parse_int_list(args.n_list),
        J_list=_parse_int_list(args.j_list),
        rho_M_list=_parse_float_list(args.rho_m_list),
        rho_S_list=_parse_float_list(args.rho_s_list),
        repeat=args.repeat,
        p=args.p,
        params=params,
        seed=args.seed,
        num_iter_max=args.num_iter_max,
        verbose=args.verbose,
    )

    output_path = Path(args.output)
    df.to_csv(output_path, index=False)
    print(f"Saved results to {output_path}")
    print_compact_summary(df)


if __name__ == "__main__":
    main()
