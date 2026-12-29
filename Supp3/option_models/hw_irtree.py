"""Fully factorized h-w IRTree for the Appendix D empirical analysis."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_r.fit import _em_loop_cached
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta


def _log_sigmoid(value: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -value)


def _log_one_minus_sigmoid(value: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, value)


class HWIRTreeSpec(ItemModelSpec):
    """Two parallel continuation trees for correct and incorrect counts.

    For k=1,...,m, the h tree models whether the correct-selection count
    continues from k-1 to k.  The w tree analogously models continuation for
    the incorrect-selection count.  The two count distributions are multiplied
    and then renormalized over the observed nonempty (h,w) state space.
    """

    name = "h-w IRTree"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name=self.name, m=m, n=n, states=states)
        self.m = int(m)
        self.n = int(n)
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.w_vals = self.s_vals - self.h_vals
        self.n_h_nodes = self.m
        self.n_w_nodes = self.n - self.m

        start = 0
        self.h_intercept_slice = slice(start, start + self.n_h_nodes)
        start = self.h_intercept_slice.stop
        self.h_slope_slice = slice(start, start + self.n_h_nodes)
        start = self.h_slope_slice.stop
        self.w_intercept_slice = slice(start, start + self.n_w_nodes)
        start = self.w_intercept_slice.stop
        self.w_slope_slice = slice(start, start + self.n_w_nodes)
        self.n_params = self.w_slope_slice.stop
        self.param_names = (
            [f"h_node{k}_intercept" for k in range(1, self.n_h_nodes + 1)]
            + [f"h_node{k}_slope" for k in range(1, self.n_h_nodes + 1)]
            + [f"w_node{k}_intercept" for k in range(1, self.n_w_nodes + 1)]
            + [f"w_node{k}_slope" for k in range(1, self.n_w_nodes + 1)]
        )
        self.design_depends_on_beta = True

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        bounds: List[Tuple[Optional[float], Optional[float]]] = []
        bounds.extend([(None, None)] * self.n_h_nodes)
        bounds.extend([(0.0, None)] * self.n_h_nodes)
        bounds.extend([(None, None)] * self.n_w_nodes)
        bounds.extend([(0.0, None)] * self.n_w_nodes)
        return bounds

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return self.n_params

    @staticmethod
    def _initial_node_intercepts(counts: np.ndarray, maximum: int) -> np.ndarray:
        values = np.zeros(maximum, dtype=np.float64)
        for node in range(1, maximum + 1):
            at_risk = float(np.sum(counts >= node - 1))
            continued = float(np.sum(counts >= node))
            probability = (continued + 0.5) / (at_risk + 1.0)
            values[node - 1] = np.log(probability / (1.0 - probability))
        return values

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        del kickoff_point
        response = np.asarray(response, dtype=np.int64)
        observed_h = self.h_vals[response]
        observed_w = self.w_vals[response]
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.h_intercept_slice] = self._initial_node_intercepts(observed_h, self.n_h_nodes)
        beta[self.h_slope_slice] = 0.5
        beta[self.w_intercept_slice] = self._initial_node_intercepts(observed_w, self.n_w_nodes)
        beta[self.w_slope_slice] = 0.5
        return beta

    @staticmethod
    def _count_logprob_and_jac(
        count: int,
        maximum: int,
        intercepts: np.ndarray,
        slopes: np.ndarray,
        latent: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nodes = intercepts[None, :] + latent[:, None] * slopes[None, :]
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(nodes, -35.0, 35.0)))
        log_probability = np.zeros(latent.shape[0], dtype=np.float64)
        derivative_nodes = np.zeros_like(nodes)

        if count > 0:
            log_probability += np.sum(_log_sigmoid(nodes[:, :count]), axis=1)
            derivative_nodes[:, :count] = 1.0 - probabilities[:, :count]
        if count < maximum:
            log_probability += _log_one_minus_sigmoid(nodes[:, count])
            derivative_nodes[:, count] = -probabilities[:, count]

        derivative_intercepts = derivative_nodes
        derivative_slopes = derivative_nodes * latent[:, None]
        return log_probability, derivative_intercepts, derivative_slopes

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        h_intercepts = beta[self.h_intercept_slice]
        h_slopes = beta[self.h_slope_slice]
        w_intercepts = beta[self.w_intercept_slice]
        w_slopes = beta[self.w_slope_slice]
        eta = np.zeros((th0.shape[0], self.S), dtype=np.float64)
        jac = np.zeros((th0.shape[0], self.S, self.n_params), dtype=np.float64)

        h_cache = {
            count: self._count_logprob_and_jac(
                count, self.n_h_nodes, h_intercepts, h_slopes, th0
            )
            for count in range(self.n_h_nodes + 1)
        }
        w_cache = {
            count: self._count_logprob_and_jac(
                count, self.n_w_nodes, w_intercepts, w_slopes, th1
            )
            for count in range(self.n_w_nodes + 1)
        }
        for state_index, (h_count, w_count) in enumerate(
            zip(self.h_vals.tolist(), self.w_vals.tolist())
        ):
            h_logp, h_intercept_jac, h_slope_jac = h_cache[int(h_count)]
            w_logp, w_intercept_jac, w_slope_jac = w_cache[int(w_count)]
            eta[:, state_index] = h_logp + w_logp
            jac[:, state_index, self.h_intercept_slice] = h_intercept_jac
            jac[:, state_index, self.h_slope_slice] = h_slope_jac
            jac[:, state_index, self.w_intercept_slice] = w_intercept_jac
            jac[:, state_index, self.w_slope_slice] = w_slope_jac
        return eta, jac

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        if beta is None:
            beta = np.r_[
                np.zeros(self.n_h_nodes),
                np.full(self.n_h_nodes, 0.5),
                np.zeros(self.n_w_nodes),
                np.full(self.n_w_nodes, 0.5),
            ]
        eta, jac = self.eta_and_jac(th0, th1, beta)
        offset = eta - np.einsum("ksr,r->ks", jac, beta, optimize=True)
        return DesignBundle(X=jac, offset=offset)

    def parameter_table(self, beta: np.ndarray) -> List[Dict[str, float | int | str]]:
        beta = np.asarray(beta, dtype=np.float64)
        rows: List[Dict[str, float | int | str]] = []
        for channel, maximum, intercept_slice, slope_slice in (
            ("h", self.n_h_nodes, self.h_intercept_slice, self.h_slope_slice),
            ("w", self.n_w_nodes, self.w_intercept_slice, self.w_slope_slice),
        ):
            for node in range(maximum):
                rows.append(
                    {
                        "channel": channel,
                        "node": node + 1,
                        "intercept": float(beta[intercept_slice][node]),
                        "slope": float(beta[slope_slice][node]),
                    }
                )
        return rows


def make_hw_irtree_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[HWIRTreeSpec]:
    return [
        HWIRTreeSpec(int(m_design[item]), int(n_design[item]), state_design[item])
        for item in range(len(m_design))
    ]


def fit_hw_irtree(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    response_index: np.ndarray,
    *,
    K_coarse: int = 11,
    K_fine: int = 31,
    max_iter_coarse: int = 30,
    max_iter_fine: int = 500,
    tol_change: float = 1e-4,
    mstep_maxiter_coarse: int = 30,
    mstep_maxiter_fine: int = 60,
    cov_init: float = 0.0,
    verbose: bool = False,
) -> Dict[str, Any]:
    del N
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_hw_irtree_specs(m_design, n_design, state_design)
    params = [
        spec.init_param(response_index[:, item]) for item, spec in enumerate(specs)
    ]
    params, coarse_ll, _, _, coarse = _em_loop_cached(
        specs,
        params,
        response_index,
        K_coarse,
        max_iter=max_iter_coarse,
        protect_iter=max_iter_coarse,
        tol_nll=-1.0,
        tol_change=tol_change,
        mstep_maxiter=mstep_maxiter_coarse,
        verbose=verbose,
        accelerate="none",
        cov=float(cov_init),
        est_cov=False,
        parameter_change_only=True,
    )
    params, log_likelihood, theta_h, theta_w, fine = _em_loop_cached(
        specs,
        params,
        response_index,
        K_fine,
        max_iter=max_iter_fine,
        protect_iter=0,
        tol_nll=-1.0,
        tol_change=tol_change,
        mstep_maxiter=mstep_maxiter_fine,
        verbose=verbose,
        accelerate="none",
        cov=float(cov_init),
        est_cov=True,
        parameter_change_only=True,
    )
    rho = float(fine["cov"])
    parameter_count = sum(spec.n_free() for spec in specs) + 1
    deviance = -2.0 * float(log_likelihood)
    converged = bool(
        fine["stop_reason"] == "param_stable"
        and np.isfinite(fine["last_param_change"])
        and float(fine["last_param_change"]) < tol_change
    )
    model_fit = {
        "LogLik": float(log_likelihood),
        "-2LL": deviance,
        "AIC": deviance + 2.0 * parameter_count,
        "BIC": deviance + np.log(P) * parameter_count,
        "CAIC": deviance + (np.log(P) + 1.0) * parameter_count,
        "param_count": parameter_count,
        "converged": converged,
        "stop_reason": str(fine["stop_reason"]),
        "n_iter": int(coarse["itertime"]) + int(fine["itertime"]),
        "last_param_change": float(fine["last_param_change"]),
    }
    return {
        "model": "h-w IRTree",
        "params": params,
        "specs": specs,
        "theta_h": theta_h,
        "theta_w": theta_w,
        "cov_est": rho,
        "modelfit": model_fit,
        "technical": {
            "coarse_log_likelihood": float(coarse_ll),
            "coarse": coarse,
            "fine": fine,
            "latent_meaning": {
                "theta_h": "correct-selection continuation tendency",
                "theta_w": "incorrect-selection continuation tendency",
            },
        },
    }
