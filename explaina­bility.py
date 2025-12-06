# explainability.py

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer


def explain_with_shap(baseline_pipeline, X_train, num_samples=200):
    """
    Use SHAP to explain the baseline model.
    Prints info and hints for plotting in notebook.
    """
    print("\n[SHAP] Running SHAP explanations on baseline model (subset)...")

    if len(X_train) > num_samples:
        X_sample = X_train.sample(num_samples, random_state=42)
    else:
        X_sample = X_train

    model = baseline_pipeline.named_steps["clf"]
    preprocessor = baseline_pipeline.named_steps["preprocess"]

    X_trans = preprocessor.transform(X_sample)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    try:
        explainer = shap.LinearExplainer(model, X_trans)
    except Exception:
        explainer = shap.KernelExplainer(model.predict_proba, X_trans)

    shap_values = explainer.shap_values(X_trans)
    print("[SHAP] Explanation computed.")
    print("  -> In a notebook, you can do: shap.summary_plot(shap_values[1], X_trans)")
    return shap_values, X_trans


def explain_with_lime(baseline_pipeline, X_train, X_test,
                      num_features=10, num_samples=5000):
    """
    Generate LIME explanations for a few test instances.
    Prints feature contributions for first 3 points.
    """
    print("\n[LIME] Running LIME explanations on baseline model...")

    preprocessor = baseline_pipeline.named_steps["preprocess"]
    clf = baseline_pipeline.named_steps["clf"]

    preprocessor.fit(X_train)

    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()
    if hasattr(X_test_trans, "toarray"):
        X_test_trans = X_test_trans.toarray()

    # Feature names
    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][2]
    ohe = preprocessor.named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(cat_cols)
    feature_names = list(num_cols) + list(cat_feature_names)

    class_names = ["<=50K", ">50K"]

    explainer = LimeTabularExplainer(
        training_data=np.array(X_train_trans),
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True
    )

    for i in range(3):
        instance = X_test_trans[i]
        exp = explainer.explain_instance(
            data_row=np.array(instance),
            predict_fn=lambda x: clf.predict_proba(x),
            num_features=num_features,
            num_samples=num_samples,
        )
        print(f"\n[LIME] Explanation for test instance {i}:")
        for feat, weight in exp.as_list():
            print(f"  {feat}: {weight:.4f}")
