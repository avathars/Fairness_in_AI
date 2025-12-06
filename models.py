# models.py

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference,
    equalized_odds_difference,
    true_positive_rate,
    false_positive_rate,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def compute_performance_metrics(y_true, y_pred):
    """Standard performance metrics as a dict."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def compute_group_fairness_metrics(y_true, y_pred, A):
    """
    Compute fairness metrics and return:
    - MetricFrame
    - demographic parity difference
    - equalized odds difference
    """
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tp_rate": true_positive_rate,
            "fp_rate": false_positive_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=A,
    )

    dp_diff = demographic_parity_difference(
        y_true=y_true, y_pred=y_pred, sensitive_features=A
    )
    eo_diff = equalized_odds_difference(
        y_true=y_true, y_pred=y_pred, sensitive_features=A
    )

    return mf, dp_diff, eo_diff


def train_baseline(preprocessor, X_train, y_train, X_test, y_test, A_test):
    """Train and evaluate the baseline logistic regression model."""
    print("Training baseline model (no fairness constraints)...")
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    perf = compute_performance_metrics(y_test, y_pred)
    mf, dp, eo = compute_group_fairness_metrics(y_test, y_pred, A_test)

    return pipeline, perf, mf, dp, eo


def train_reweighed(preprocessor, X_train, y_train, X_test, y_test, A_train, A_test, sample_weights):
    """Pre-processing fairness: reweighing + logistic regression."""
    print("Training reweighed model (pre-processing)...")

    clf = LogisticRegression(max_iter=1000, n_jobs=-1)

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    pipeline.fit(X_train, y_train, clf__sample_weight=sample_weights)
    y_pred = pipeline.predict(X_test)

    perf = compute_performance_metrics(y_test, y_pred)
    mf, dp, eo = compute_group_fairness_metrics(y_test, y_pred, A_test)

    return pipeline, perf, mf, dp, eo


def train_inprocessing(preprocessor, X_train, y_train, X_test, y_test, A_train, A_test):
    """In-processing fairness: ExponentiatedGradient with Demographic Parity."""
    print("Training in-processing fairness model (ExponentiatedGradient)...")

    base_estimator = LogisticRegression(max_iter=1000, n_jobs=-1)

    preprocessor.fit(X_train)
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()
    if hasattr(X_test_trans, "toarray"):
        X_test_trans = X_test_trans.toarray()

    constraint = DemographicParity()
    fair_clf = ExponentiatedGradient(
        estimator=base_estimator,
        constraints=constraint,
        eps=0.01,
    )

    fair_clf.fit(X_train_trans, y_train, sensitive_features=A_train)
    y_pred = fair_clf.predict(X_test_trans)

    perf = compute_performance_metrics(y_test, y_pred)
    mf, dp, eo = compute_group_fairness_metrics(y_test, y_pred, A_test)

    return fair_clf, perf, mf, dp, eo, preprocessor


def train_postprocessing(baseline_pipeline, X_train, y_train, X_test, y_test, A_train, A_test):
    """Post-processing fairness: ThresholdOptimizer with Equalized Odds."""
    print("Training post-processing fairness model (ThresholdOptimizer)...")

    postproc = ThresholdOptimizer(
        estimator=baseline_pipeline,
        constraints="equalized_odds",
        predict_method="predict_proba",
    )

    postproc.fit(X_train, y_train, sensitive_features=A_train)
    y_pred = postproc.predict(X_test, sensitive_features=A_test)

    perf = compute_performance_metrics(y_test, y_pred)
    mf, dp, eo = compute_group_fairness_metrics(y_test, y_pred, A_test)

    return postproc, perf, mf, dp, eo
