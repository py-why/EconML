# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

import unittest
import numpy as np
import pytest
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import (ElasticNetCV, Lasso, LassoCV, LinearRegression, LogisticRegression,
                                  LogisticRegressionCV, MultiTaskElasticNetCV, MultiTaskLassoCV,
                                  RidgeCV, RidgeClassifierCV)
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.preprocessing import PolynomialFeatures
from econml.dml import LinearDML
from econml.sklearn_extensions.linear_model import WeightedLassoCVWrapper
from econml.sklearn_extensions.model_selection import SklearnCVSelector, get_selector
from econml.utilities import MultiModelWrapper
from econml.dr import LinearDRLearner


@pytest.mark.parametrize("model,multi_output", [
    (LassoCV(positive=True, max_iter=2500, tol=1e-5, selection="random", random_state=7, copy_X=False), False),
    (ElasticNetCV(positive=True, max_iter=2500, tol=1e-5, selection="random", random_state=7, copy_X=False), False),
    (MultiTaskLassoCV(max_iter=2500, tol=1e-5, selection="random", random_state=7, copy_X=False), True),
    (MultiTaskElasticNetCV(max_iter=2500, tol=1e-5, selection="random", random_state=7, copy_X=False), True),
])
def test_sklearn_cv_selector_preserves_elastic_net_hyperparameters(model, multi_output):
    """Ensure SklearnCVSelector preserves configured hyperparameters and fitted state on conversion."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 3))
    y_1d = -2.0 * X[:, 0] + rng.normal(scale=0.1, size=120)
    y = np.column_stack([y_1d, 1.5 * X[:, 1] + rng.normal(scale=0.1, size=120)]) if multi_output else y_1d
    folds = list(KFold(3).split(X))

    selector = SklearnCVSelector(model)
    selector.train(True, folds, X, y)
    best = selector.best_model

    assert best.max_iter == 2500
    assert best.tol == 1e-5
    assert best.selection == "random"
    assert best.random_state == 7
    assert best.copy_X is False
    np.testing.assert_allclose(best.dual_gap_, selector.searcher.dual_gap_)
    assert best.n_iter_ == selector.searcher.n_iter_
    np.testing.assert_allclose(selector.predict(X[:10]), selector.searcher.predict(X[:10]))
    np.testing.assert_allclose(selector.score(X, y), selector.searcher.score(X, y))

    if not multi_output:
        assert best.positive is True
        selector.train(False, None, X, y)
        assert best.positive is True
        assert np.all(best.coef_ >= 0)
    else:
        selector.train(False, None, X, y)
        assert best.max_iter == 2500


@pytest.mark.parametrize("n_classes", [2, 3])
def test_sklearn_cv_selector_ridge_classifier_preserves_state(n_classes):
    """Ensure converted RidgeClassifierCV keeps class_weight, _label_binarizer, and classes_."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] > 0).astype(int) if n_classes == 2 else np.digitize(X[:, 0], [-0.4, 0.4])
    folds = list(KFold(3).split(X))

    selector = SklearnCVSelector(RidgeClassifierCV(class_weight="balanced"))
    selector.train(True, folds, X, y)
    best = selector.best_model

    assert best.class_weight == "balanced"
    np.testing.assert_array_equal(best.classes_, selector.searcher.classes_)
    np.testing.assert_array_equal(selector.predict(X), selector.searcher.predict(X))
    np.testing.assert_allclose(selector.score(X, y), selector.searcher.score(X, y))

    selector.train(False, None, X, y)
    assert best.class_weight == "balanced"
    assert selector.predict(X[:5]).shape == (5,)


@pytest.mark.parametrize("target_kind", ["1d", "2d_single", "2d_multi"])
def test_sklearn_cv_selector_weighted_lasso_wrapper_preserves_state(target_kind):
    """Ensure converted WeightedLassoCVWrapper can predict/score immediately and keeps params on refit."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 3))
    y_1d = 2.0 * X[:, 0] + rng.normal(scale=0.1, size=120)
    if target_kind == "1d":
        y = y_1d
    elif target_kind == "2d_single":
        y = y_1d[:, None]
    else:
        y = np.column_stack([y_1d, -1.5 * X[:, 1] + rng.normal(scale=0.1, size=120)])
    sample_weight = rng.uniform(0.5, 2.0, size=len(X))
    folds = list(KFold(3).split(X))

    model = WeightedLassoCVWrapper(max_iter=2500, tol=1e-5, selection="random", random_state=7, copy_X=False)
    selector = SklearnCVSelector(model)
    selector.train(True, folds, X, y, sample_weight=sample_weight)
    best = selector.best_model

    assert best.max_iter == 2500
    assert best.tol == 1e-5
    assert best.selection == "random"
    assert best.random_state == 7
    assert best.copy_X is False
    np.testing.assert_allclose(best.alpha, selector.searcher.alpha_)
    np.testing.assert_allclose(best.dual_gap_, selector.searcher.dual_gap_)
    assert best.n_iter_ == selector.searcher.n_iter_

    pred_converted = selector.predict(X[:10])
    pred_searcher = selector.searcher.predict(X[:10])
    assert pred_converted.shape == pred_searcher.shape
    np.testing.assert_allclose(pred_converted, pred_searcher)
    np.testing.assert_allclose(selector.score(X, y), selector.searcher.score(X, y))

    selector.train(False, None, X, y, sample_weight=sample_weight)
    assert best.max_iter == 2500
    assert best.tol == 1e-5
    assert best.selection == "random"
    assert best.random_state == 7
    assert best.copy_X is False
    assert selector.predict(X[:10]).shape == pred_searcher.shape


@pytest.mark.parametrize("model,weighted", [
    (MultiTaskElasticNetCV(), False),
    (MultiTaskLassoCV(), False),
    (WeightedLassoCVWrapper(), False),
    (WeightedLassoCVWrapper(), True),
])
def test_multitask_selector_score_output_variance(model, weighted):
    """Check CV-MSE normalization against mean per-output variance, including duplicated outputs.

    Independent output shifts and permutations must preserve scores and MSE paths,
    with or without sample weights.
    """
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 3))
    y = rng.normal(size=(150, 2)) * [1, 3] + [10, -20]
    folds = list(KFold(3).split(X))
    kwargs = {"sample_weight": rng.uniform(.5, 2, len(y))} if weighted else {}
    scores = []
    mse_paths = []
    for target in [y, y + [1000, -300], y[:, ::-1], np.tile(y, (1, 2))]:
        selector = get_selector(model, is_discrete=False)
        selector.train(True, folds, X, target, **kwargs)
        min_mse = np.min(np.mean(selector.searcher.mse_path_, axis=-1))
        expected_variance = np.mean([np.var(target[:, j]) for j in range(target.shape[1])])
        np.testing.assert_allclose(selector.best_score, 1 - min_mse / expected_variance)
        scores.append(selector.best_score)
        mse_paths.append(selector.searcher.mse_path_)
    np.testing.assert_allclose(scores[:3], scores[0], atol=1e-10)
    for path in mse_paths[1:3]:
        np.testing.assert_allclose(path, mse_paths[0], atol=1e-10)


@pytest.mark.parametrize("model", [ElasticNetCV(), LassoCV(), WeightedLassoCVWrapper()])
@pytest.mark.parametrize("weighted", [False, True])
def test_single_output_selector_score_variance(model, weighted):
    """Check that single-output CV-MSE scores retain the unweighted target-variance denominator.

    Vector, singleton-column, and shifted targets must give the same score, even with weighted CV.
    """
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 3))
    y = X[:, 0] + rng.normal(size=150)
    folds = list(KFold(3).split(X))
    kwargs = {"sample_weight": rng.uniform(.5, 2, len(y))} if weighted else {}
    scores = []
    for target in [y, y[:, None], y + 1000]:
        selector = get_selector(model, is_discrete=False)
        selector.train(True, folds, X, target, **kwargs)
        min_mse = np.min(np.mean(selector.searcher.mse_path_, axis=-1))
        np.testing.assert_allclose(selector.best_score, 1 - min_mse / np.var(target))
        scores.append(selector.best_score)
    np.testing.assert_allclose(scores, scores[0], atol=1e-10)


class TestModelSelection(unittest.TestCase):

    def _simple_dgp(self, n, d_x, d_w, discrete_treatment):
        n = 500  # keep the data set small since we're testing a lot of models and don't care about the results
        X = np.random.normal(size=(n, d_x))
        W = np.random.normal(size=(n, d_w))
        alpha = np.random.normal(size=(X.shape[1]))
        n_f = d_w + d_x
        beta = np.random.normal(size=(n_f,))
        gamma = np.random.normal(size=(n_f,))
        XW = np.hstack([X, W])
        if discrete_treatment:
            T = np.random.binomial(1, expit(XW @ beta))
        else:
            T = XW @ beta + np.random.normal(size=(n,))
        Y = (X @ alpha) * T + XW @ gamma + np.random.normal(size=(n,))
        return Y, T, X, W

    def test_poly(self):
        # tests that we can recover the right degree of polynomial features
        # implicitly also tests ability to handle pipelines
        # since 'poly' uses pipelines containing PolynomialFeatures
        n = 5000
        X = np.random.normal(size=(n, 2))
        W = np.random.normal(size=(n, 3))

        for true_d in range(1, 4):
            with self.subTest(true_d=true_d):
                pf = PolynomialFeatures(degree=true_d)

                fts = pf.fit_transform(np.hstack([X, W]))
                k = fts.shape[1]
                m = X.shape[1] + W.shape[1]

                alpha_x = np.random.normal(size=(X.shape[1],))
                alpha_1 = np.random.normal(size=())
                beta = np.random.normal(size=(k,))
                gamma = np.random.normal(size=(k,))

                # generate larger coefficients in a set of high degree features,
                # weighted towards higher degree features
                ft_inds_beta = np.random.choice(k, size=m, replace=False, p=np.arange(k) / np.sum(np.arange(k)))
                ft_inds_gamma = np.random.choice(k, size=m, replace=False, p=np.arange(k) / np.sum(np.arange(k)))

                beta[ft_inds_beta] = 10 * np.random.normal(1, size=(m,))
                gamma[ft_inds_gamma] = 10 * np.random.normal(1, size=(m,))

                t = fts @ beta + np.random.normal(scale=4, size=(n,))
                y = np.random.normal(size=(n,)) + t * (alpha_1 + X @ alpha_x) + fts @ gamma

                # just test a polynomial T model, since for Y the correct degree also depends on
                # the interation of T and X
                mdl = LinearDML(model_t='poly',
                                model_y=LinearRegression()).fit(y, t, X=X, W=W)
                for t in mdl.models_t[0]:
                    self.assertEqual(t[0].degree, true_d)

    def test_all_strings(self):
        for discrete_treatment in [True, False]:
            Y, T, X, W = self._simple_dgp(500, 2, 3, discrete_treatment)
            for model_t in ['auto', 'linear', 'poly', 'forest', 'gbf', 'nnet', 'automl']:
                with self.subTest(model_t=model_t, discrete_treatment=discrete_treatment):
                    mdl = LinearDML(model_t=model_t,
                                    discrete_treatment=discrete_treatment,
                                    model_y=LinearRegression())
                    mdl.fit(Y, T, X=X, W=W)

            model_t = 'some_random_string'
            with self.subTest(model_t=model_t, discrete_treatment=True):
                mdl = LinearDML(model_t=model_t,
                                discrete_treatment=discrete_treatment,
                                model_y=LinearRegression())
                with self.assertRaises(ValueError):
                    mdl.fit(Y, T, X=X, W=W)

    def test_list_selection(self):
        Y, T, X, W = self._simple_dgp(500, 2, 3, False)

        # test corner case with just one model in a list
        mdl = LinearDML(model_t=[LinearRegression()],
                        model_y=LinearRegression())
        mdl.fit(Y, T, X=X, W=W)

        # test corner case with empty list
        with self.assertRaises(Exception):
            mdl = LinearDML(model_t=[],
                            model_y=LinearRegression())
            mdl.fit(Y, T, X=X, W=W)

        # test selecting between two fixed models
        mdl = LinearDML(model_t=[LinearRegression(), RandomForestRegressor()],
                        model_y=LinearRegression())
        mdl.fit(Y, T, X=X, W=W)
        # DGP is a linear model, so linear regression should fit better
        assert isinstance(mdl.models_t[0][0], LinearRegression)

        T2 = T + 10 * (X[:, 1] > 0)  # add a non-linear effect
        mdl.fit(Y, T2, X=X, W=W)
        # DGP is now non-linear, so random forest should fit better
        assert isinstance(mdl.models_t[0][0], RandomForestRegressor)

    def test_sklearn_model_selection(self):
        for is_discrete, mdls in [(True, [LogisticRegressionCV(), RidgeClassifierCV(),
                                          GridSearchCV(LogisticRegression(), {'C': [1, 10]}),
                                          RandomizedSearchCV(LogisticRegression(), {'C': [1, 10]})]),
                                  (False, [ElasticNetCV(), LassoCV(), RidgeCV(),
                                           MultiTaskElasticNetCV(), MultiTaskLassoCV(), WeightedLassoCVWrapper(),
                                           GridSearchCV(Lasso(), {'alpha': [0.1, 1]}),
                                           RandomizedSearchCV(Lasso(), {'alpha': [0.1, 1]})])]:
            Y, T, X, W = self._simple_dgp(500, 2, 3, is_discrete)
            T2 = np.tile(T.reshape(-1, 1), (1, 2))  # multi-column T
            for mdl in mdls:
                # these models only work on multi-output data
                use_array = isinstance(mdl, (MultiTaskElasticNetCV, MultiTaskLassoCV))
                with self.subTest(model=type(mdl).__name__):
                    est = LinearDML(model_t=mdl,
                                    discrete_treatment=is_discrete,
                                    model_y=LinearRegression())
                    est.fit(Y, T2 if use_array else T, X=X, W=W)

    def test_fixed_model_scoring(self):
        Y, T, X, W = self._simple_dgp(500, 2, 3, True)

        # MultiModelWrapper doesn't support scoring; that should be fine when not compared to other models
        mdl = LinearDRLearner(model_regression=MultiModelWrapper(LassoCV(), LassoCV()),
                              model_propensity=LogisticRegressionCV())
        mdl.fit(Y, T, X=X, W=W)

        # on the other hand, when we need to compare the score to other models, it should raise an error
        with self.assertRaises(Exception):
            mdl = LinearDRLearner(model_regression=[MultiModelWrapper(LassoCV(), LassoCV()), Lasso()],
                                  model_propensity=LogisticRegressionCV())
            mdl.fit(Y, T, X=X, W=W)
