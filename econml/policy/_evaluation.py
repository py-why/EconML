# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

import numpy as np
from scipy.linalg import norm
from sklearn.utils.validation import check_array

from ..inference import NormalInferenceResults


def _policy_probabilities(policy, name, n_samples, n_arms):
    """Convert one action per sample or an action distribution to probabilities."""
    values = check_array(policy, ensure_2d=False, dtype=np.float64, input_name=name)
    if values.ndim == 1:
        if values.shape != (n_samples,):
            raise ValueError(f"{name} must have one action per sample.")
        if np.any(values < 0) or np.any(values >= n_arms) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} action indices must be integers from 0 to {n_arms - 1}.")
        probabilities = np.zeros((n_samples, n_arms))
        probabilities[np.arange(n_samples), values.astype(np.intp)] = 1
        return probabilities

    if values.shape != (n_samples, n_arms):
        raise ValueError(f"{name} probabilities must have shape ({n_samples}, {n_arms}), including control.")
    if np.any(values < 0) or np.any(values > 1) or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-7):
        raise ValueError(f"{name} probabilities must lie in [0, 1] and sum to one in each row.")
    return values


def policy_value_difference(dr_effects, policy, reference_policy, *, sample_weight=None):
    """
    Estimate the difference in value between two fixed treatment policies.

    Both policies are evaluated on the same observations. The standard error
    uses their paired differences, accounting for covariance between the two
    policies' estimated rewards.

    Parameters
    ----------
    dr_effects : array_like of shape (n_samples, n_arms - 1) or (n_samples,)
        Doubly robust pseudo-outcome differences for each active treatment
        compared with control, such as the fitted ``dr_val_`` attribute of
        :class:`~econml.validate.DRTester`. Column j corresponds to arm j + 1.
        A vector is accepted for a single active treatment. Use out-of-fold
        or independently estimated nuisance predictions.
    policy : array_like of shape (n_samples,) or (n_samples, n_arms)
        Zero-based action indices, or per-row treatment probabilities including
        control in column zero. Use the arm order of the pseudo-outcomes.
    reference_policy : array_like of shape (n_samples,) or (n_samples, n_arms)
        The comparison policy in either of the same formats.
    sample_weight : array_like of shape (n_samples,), optional
        Nonnegative weights defining the target population, such as fixed
        functions of baseline covariates. At least two observations must have
        positive weight. Zero-weight observations are excluded. The weights
        are normalized and are not interpreted as replication counts.

    Returns
    -------
    result : NormalInferenceResults
        Scalar ``point_estimate`` of the value of policy minus the value of
        reference_policy, paired ``stderr``, and normal interval ``conf_int``.
        Positive differences favor policy when larger outcomes are preferable.

    Notes
    -----
    Inference assumes independent evaluation observations, overlap for the
    evaluated actions and policies specified or trained independently of the
    evaluation data. Under consistency and conditional exchangeability the
    score identifies the causal contrast if either nuisance model is correct.
    Normal inference requires a finite second moment and negligible
    first-order bias of the estimated scores, for example from cross-fitting
    with sufficiently accurate outcome and propensity models.
    """
    effects = check_array(dr_effects, ensure_2d=False, dtype=np.float64, ensure_min_samples=2, input_name='dr_effects')
    if effects.ndim == 1:
        effects = effects[:, None]
    n_samples, n_effects = effects.shape
    if n_effects == 0:
        raise ValueError("dr_effects must contain at least one active treatment.")

    target = _policy_probabilities(policy, 'policy', n_samples, n_effects + 1)
    reference = _policy_probabilities(reference_policy, 'reference_policy', n_samples, n_effects + 1)
    if sample_weight is None:
        weights = np.ones(n_samples)
    else:
        weights = check_array(sample_weight, ensure_2d=False, dtype=np.float64,
                              ensure_min_samples=0, input_name='sample_weight')
        if weights.shape != (n_samples,) or np.any(weights < 0):
            raise ValueError("sample_weight must contain one nonnegative weight per sample.")
        keep = weights > 0
        if np.count_nonzero(keep) < 2:
            raise ValueError("At least two samples must have positive weight.")
        effects, target, reference, weights = effects[keep], target[keep], reference[keep], weights[keep]
    weights = weights / weights.max()
    weights /= weights.sum()

    # Control cancels because each policy assigns total probability one.
    # Weight the arm contributions before summing: a row's unweighted gain
    # can overflow even when its contribution to the estimate is finite.
    contributions = (target[:, 1:] - reference[:, 1:]) * effects
    contributions *= weights[:, None]
    # Reserve headroom only when summation or centering could overflow.
    # Inactive arms contribute zero regardless of their outcome scale.
    exponent = int(np.frexp(np.max(np.abs(contributions)))[1])
    headroom = (contributions.size - 1).bit_length() + 2
    shift = max(0, exponent + headroom - np.finfo(np.float64).maxexp)
    weighted_gains = np.ldexp(contributions, -shift).sum(axis=1)
    estimate = weighted_gains.sum()
    # The centered contributions linearize the ratio defining the weighted mean.
    n = len(weights)
    stderr = norm(weighted_gains - weights * estimate) * np.sqrt(n / (n - 1))
    estimate, stderr = np.ldexp([estimate, stderr], shift)

    return NormalInferenceResults(d_t=None, d_y=1, pred=estimate, pred_stderr=stderr, mean_pred_stderr=None,
                                  inf_type='policy_value_difference')
