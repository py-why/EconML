Validation
======================

Validating causal estimates is inherently challenging, as the true counterfactual outcome for a given treatment is
unobservable. However, there are several checks and tools available in EconML to help assess the credibility of causal
estimates.


Sensitivity Analysis
---------------------

For many EconML estimators, unobserved confounding can lead to biased causal estimates.
Moreover, it is impossible to prove the absence of unobserved confounders.
This is a fundamental problem for observational causal inference.

To mitigate this problem, EconML provides a suite of sensitivity analysis tools,
based on [Chernozhukov2022]_,
to assess the robustness of causal estimates to unobserved confounding. 

Specifically, select estimators (subclasses of :class:`.DML` and :class:`.DRLearner`)
have access to ``sensitivity_analysis``, ``robustness_value``, and ``sensitivity_summary`` methods.

``sensitivity_analysis`` provides an updated confidence interval for the ATE based on a specified level of unobserved confounding.


``robustness_value`` computes the minimum level of unobserved confounding required
so that confidence intervals around the ATE would begin to include the given point (0 by default).


``sensitivity_summary`` provides a summary of the the two above methods.

DRTester
----------------

EconML provides the :class:`.DRTester` class, which implements Best Linear Predictor (BLP), calibration r-squared,
and uplift modeling methods for validation.

See an example notebook `here <https://github.com/py-why/EconML/blob/main/notebooks/CATE%20validation.ipynb>`__.

Comparing two treatment rankings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`.DRTester.compare_qini` answers whether one rule prioritizes people with
larger treatment benefits more effectively than another. Fit both rules on
training data independent of the evaluation sample. Supply their evaluation
scores in the same row order used for fitting the nuisance models, for example::

    tester.fit_nuisance(X_eval, treatment_eval, outcome_eval)
    scores = candidate.effect(X_eval)
    reference = baseline.effect(X_eval)
    comparison = tester.compare_qini(scores, reference)
    print(comparison.summary())

The population Qini coefficient of a rule :math:`S` is the area between its gain
curve and random allocation over all treatment fractions. Equivalently, it is
:math:`E[(F_{S,\mathrm{mid}}(S)-1/2)\tau(X)]`, with half credit for tied ranks
(see `Yadlowsky et al., eq. 2.5 <https://doi.org/10.1080/01621459.2024.2393466>`_).
With doubly robust effect scores :math:`\Gamma_i`, averaging the pair kernel

.. math::

   h_S(i,j) = \tfrac{1}{4}(\Gamma_i-\Gamma_j)\,\mathrm{sign}(S_i-S_j)

over distinct pairs estimates this coefficient. The method sorts the scores and aggregates within tied groups,
calculating both coefficients and their difference in :math:`O(n \log n)`
time per treatment. It evaluates all treatment fractions in the validation
sample. :meth:`.DRTester.evaluate_uplift` constructs a curve using
training-sample percentile thresholds.

A positive difference favors the candidate. Computing the difference jointly
preserves small contrasts when large shared gains round the two reported
coefficients to the same floating-point value. The interval uses a paired row
jackknife, so it includes covariance between the two estimates. The rules must
be fixed before evaluating them. Searching over rules on the same data changes
the interpretation of the interval. With multiple treatments, each column
specifies a separate ranking for the corresponding arm versus control. Intervals
are pointwise. Optional evaluation weights reweight the distribution of people
whose benefits the rules prioritize. For inference, each positive-weight row is
one independent unit, and deleting it removes every pair containing it.

Scoring
-------

Many EconML estimators implement a ``.score`` method to evaluate the goodness-of-fit of the final model. While it may be 
difficult to make direct sense of results from ``.score``, EconML offers the :class:`RScorer` class to facilitate model 
selection based on scoring.

:class:`RScorer` enables comparison and selection among different causal models.

See an example notebook `here
<https://github.com/py-why/EconML/blob/main/notebooks/Causal%20Model%20Selection%20with%20the%20RScorer.ipynb>`__.

Confidence Intervals and Inference
----------------------------------

Most EconML estimators allow for inference, including standard errors, confidence intervals, and p-values for
estimated effects. A common validation approach is to check whether the p-values are below a chosen significance level
(e.g., 0.05). If not, the null hypothesis that the causal effect is zero cannot be rejected.

**Note:** Inference results are only valid if the model specification is correct. For example, if a linear model is used
but the true data-generating process is nonlinear, the inference may not be reliable. It is generally not possible to
guarantee correct specification, so p-value inspection should be considered a surface-level check.

DoWhy Refutation Tests
----------------------

The DoWhy library, which complements EconML, includes several refutation tests for validating causal estimates. These
tests work by comparing the original causal estimate to estimates obtained from perturbed versions of the data, helping
to assess the robustness of causal conclusions.