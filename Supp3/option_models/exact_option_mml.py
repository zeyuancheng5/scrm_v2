"""MML fits of the Bo option model and Zhou-Guo MRM on nonempty patterns."""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def nonempty_patterns(number_options: int) -> np.ndarray:
    return np.asarray(
        [
            [(mask >> option) & 1 for option in range(number_options)]
            for mask in range(1, 1 << number_options)
        ],
        dtype=np.float64,
    )


def pattern_indices(option_binary: np.ndarray) -> np.ndarray:
    option_binary = np.asarray(option_binary, dtype=np.int64)
    powers = 1 << np.arange(option_binary.shape[2], dtype=np.int64)
    masks = np.sum(option_binary * powers[None, None, :], axis=2)
    if np.any(masks == 0):
        raise ValueError("The empirical support excludes empty option combinations")
    return masks - 1


def quadrature(number_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.hermite.hermgauss(number_nodes)
    return nodes * np.sqrt(2.0), weights / np.sqrt(np.pi)


def item_log_probabilities(
    parameter: np.ndarray,
    nodes: np.ndarray,
    patterns: np.ndarray,
    model: str,
) -> np.ndarray:
    number_options = patterns.shape[1]
    slopes = parameter[:number_options]
    intercepts = parameter[number_options:]
    if model not in ("Bo", "MRM"):
        raise ValueError("model must be Bo or MRM")
    eta = np.outer(nodes, patterns @ slopes) + (patterns @ intercepts)[None, :]
    return eta - logsumexp(eta, axis=1, keepdims=True)


def e_step(
    parameters: Sequence[np.ndarray],
    responses: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    patterns: np.ndarray,
    model: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    persons = responses.shape[0]
    log_likelihood = np.zeros((persons, nodes.size), dtype=np.float64)
    number_options = patterns.shape[1]
    for item, parameter in enumerate(parameters):
        log_probabilities = item_log_probabilities(parameter, nodes, patterns, model)
        log_likelihood += log_probabilities[:, responses[:, item]].T
    log_posterior = log_likelihood + np.log(weights)[None, :]
    marginal = logsumexp(log_posterior, axis=1)
    posterior = np.exp(log_posterior - marginal[:, None])
    return posterior, posterior @ nodes, float(np.sum(marginal))


def item_objective(
    parameter: np.ndarray,
    posterior: np.ndarray,
    response: np.ndarray,
    nodes: np.ndarray,
    patterns: np.ndarray,
    model: str,
) -> Tuple[float, np.ndarray]:
    number_options = patterns.shape[1]
    slopes = parameter[:number_options]
    log_probabilities = item_log_probabilities(parameter, nodes, patterns, model)
    probabilities = np.exp(log_probabilities)
    observed = patterns[response]
    expected = probabilities @ patterns
    differences = observed[:, None, :] - expected[None, :, :]
    weighted = posterior[:, :, None] * differences
    if model not in ("Bo", "MRM"):
        raise ValueError("model must be Bo or MRM")
    gradient_slopes = np.sum(weighted * nodes[None, :, None], axis=(0, 1))
    gradient_second = np.sum(weighted, axis=(0, 1))
    value = -float(np.sum(posterior * log_probabilities[:, response].T))
    gradient = -np.concatenate([gradient_slopes, gradient_second])
    return value, gradient


def initial_parameters(keys: Sequence[str], number_options: int) -> list[np.ndarray]:
    option_labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parameters = []
    for key in keys:
        slopes = np.asarray(
            [0.7 if option_labels[option] in key else -0.7 for option in range(number_options)],
            dtype=np.float64,
        )
        parameters.append(np.r_[slopes, np.zeros(number_options)])
    return parameters


def parameter_bounds(
    model: str, keys: Sequence[str], number_options: int
) -> list[list[Tuple[float | None, float | None]]]:
    option_labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    outputs = []
    for key in keys:
        if model == "Bo":
            epsilon = 1e-8
            slope_bounds = [
                (epsilon, None)
                if option_labels[option] in key
                else (None, -epsilon)
                for option in range(number_options)
            ]
        elif model == "MRM":
            slope_bounds = [(None, None)] * number_options
        else:
            raise ValueError("model must be Bo or MRM")
        outputs.append(slope_bounds + [(None, None)] * number_options)
    return outputs


def fit_exact_option_model(
    option_binary: np.ndarray,
    keys: Sequence[str],
    *,
    model: str,
    number_nodes: int = 41,
    maximum_iterations: int = 500,
    tolerance: float = 1e-4,
    mstep_iterations: int = 80,
    verbose: bool = False,
) -> Dict[str, Any]:
    option_binary = np.asarray(option_binary, dtype=np.int64)
    persons, items, number_options = option_binary.shape
    patterns = nonempty_patterns(number_options)
    responses = pattern_indices(option_binary)
    nodes, weights = quadrature(number_nodes)
    parameters = initial_parameters(keys, number_options)
    bounds = parameter_bounds(model, keys, number_options)
    history = []
    last_change = float("inf")
    converged = False

    for iteration in range(maximum_iterations):
        posterior, scores, log_likelihood = e_step(
            parameters, responses, nodes, weights, patterns, model
        )
        old_parameters = [parameter.copy() for parameter in parameters]
        for item in range(items):
            def objective(parameter: np.ndarray, item: int = item):
                return item_objective(
                    parameter,
                    posterior,
                    responses[:, item],
                    nodes,
                    patterns,
                    model,
                )

            result = minimize(
                lambda parameter: objective(parameter)[0],
                parameters[item],
                jac=lambda parameter: objective(parameter)[1],
                bounds=bounds[item],
                method="L-BFGS-B",
                options={"maxiter": mstep_iterations, "ftol": 1e-11},
            )
            parameters[item] = np.asarray(result.x, dtype=np.float64)
        last_change = max(
            float(np.max(np.abs(current - previous)))
            for current, previous in zip(parameters, old_parameters)
        )
        history.append(float(log_likelihood))
        if verbose:
            print(
                f"{model} iteration={iteration + 1} LL={log_likelihood:.4f} "
                f"max_change={last_change:.3e}",
                flush=True,
            )
        if np.isfinite(last_change) and last_change < tolerance:
            converged = True
            break

    posterior, scores, log_likelihood = e_step(
        parameters, responses, nodes, weights, patterns, model
    )
    if model == "MRM":
        exact_correct = np.mean(
            np.all(
                option_binary
                == np.asarray(
                    [
                        [int(label in key) for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:number_options]]
                        for key in keys
                    ]
                )[None, :, :],
                axis=2,
            ),
            axis=1,
        )
        if np.corrcoef(scores, exact_correct)[0, 1] < 0:
            scores = -scores
            for item in range(items):
                parameters[item][:number_options] *= -1.0

    parameter_count = 2 * number_options * items
    deviance = -2.0 * log_likelihood
    return {
        "model": model,
        "observation_space": f"{patterns.shape[0]} nonempty exact option combinations",
        "params": np.stack(parameters),
        "eap_theta": scores,
        "patterns": patterns,
        "response_index": responses,
        "modelfit": {
            "LogLik": log_likelihood,
            "-2LL": deviance,
            "AIC": deviance + 2.0 * parameter_count,
            "BIC": deviance + np.log(persons) * parameter_count,
            "CAIC": deviance + (np.log(persons) + 1.0) * parameter_count,
            "param_count": parameter_count,
            "converged": converged,
            "stop_reason": "param_stable" if converged else "max_iter",
            "n_iter": len(history),
            "last_param_change": last_change,
            "history": history,
        },
    }
