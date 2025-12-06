# main.py

from sklearn.model_selection import train_test_split

from data_pre import load_adult_data, build_preprocessor, compute_reweighing_weights
from models import (
    train_baseline,
    train_reweighed,
    train_inprocessing,
    train_postprocessing,
)
from explainability import explain_with_shap, explain_with_lime
from bayesian_analysis import build_probabilistic_model, analyze_bias_with_prob_model
from visualize import plot_performance, plot_fairness


# Turn these ON later if everything else works
RUN_SHAP = False   # set to True after pipeline confirmed
RUN_LIME = False   # set to True after pipeline confirmed


def print_metrics_nicely(name, perf, mf, dp, eo):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)
    print("Performance metrics:")
    for k, v in perf.items():
        print(f"  {k:10s}: {v:.4f}")

    print("\nGroup-wise metrics (by protected attribute):")
    print(mf.by_group)

    print("\nFairness summary:")
    print(f"  Demographic parity diff : {dp:.4f}")
    print(f"  Equalized odds diff     : {eo:.4f}")
    print("=" * 70 + "\n")


def main():
    print(">>> Starting fairness pipeline...")

    # --------------------------
    # Load data & split
    # --------------------------
    print(">>> Loading Adult dataset...")
    X, y, A = load_adult_data()
    print(f">>> Data loaded: X shape = {X.shape}, y len = {len(y)}, A len = {len(A)}")

    print(">>> Splitting train/test...")
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.3, random_state=42, stratify=y
    )
    print(">>> Split done.")

    print(">>> Building preprocessor...")
    preprocessor, cat_cols, num_cols = build_preprocessor(X_train)
    print(f">>> Preprocessor ready. Num cols: {len(num_cols)}, Cat cols: {len(cat_cols)}")

    results_for_plots = {}

    # --------------------------
    # Baseline
    # --------------------------
    print(">>> Training BASELINE model...")
    baseline_pipeline, perf_base, mf_base, dp_base, eo_base = train_baseline(
        preprocessor, X_train, y_train, X_test, y_test, A_test
    )
    print_metrics_nicely("BASELINE MODEL", perf_base, mf_base, dp_base, eo_base)

    results_for_plots["baseline"] = {
        "perf": perf_base,
        "dp": dp_base,
        "eo": eo_base,
    }

    # --------------------------
    # Pre-processing: reweighing
    # --------------------------
    print(">>> Computing sample weights for REWEIGHING...")
    sample_weights = compute_reweighing_weights(y_train, A_train)

    print(">>> Training REWEIGHED model...")
    reweighed_pipeline, perf_rw, mf_rw, dp_rw, eo_rw = train_reweighed(
        preprocessor, X_train, y_train, X_test, y_test, A_train, A_test, sample_weights
    )
    print_metrics_nicely("PRE-PROCESSING: REWEIGHING", perf_rw, mf_rw, dp_rw, eo_rw)

    results_for_plots["reweighed"] = {
        "perf": perf_rw,
        "dp": dp_rw,
        "eo": eo_rw,
    }

    # --------------------------
    # In-processing: ExponentiatedGradient
    # --------------------------
    print(">>> Training IN-PROCESSING (ExponentiatedGradient) model...")
    fair_clf, perf_in, mf_in, dp_in, eo_in, preproc_in = train_inprocessing(
        preprocessor, X_train, y_train, X_test, y_test, A_train, A_test
    )
    print_metrics_nicely("IN-PROCESSING: ExponentiatedGradient", perf_in, mf_in, dp_in, eo_in)

    results_for_plots["inprocessing"] = {
        "perf": perf_in,
        "dp": dp_in,
        "eo": eo_in,
    }

    # --------------------------
    # Post-processing: ThresholdOptimizer
    # --------------------------
    print(">>> Training POST-PROCESSING (ThresholdOptimizer) model...")
    postproc, perf_post, mf_post, dp_post, eo_post = train_postprocessing(
        baseline_pipeline, X_train, y_train, X_test, y_test, A_train, A_test
    )
    print_metrics_nicely("POST-PROCESSING: ThresholdOptimizer", perf_post, mf_post, dp_post, eo_post)

    results_for_plots["postprocessing"] = {
        "perf": perf_post,
        "dp": dp_post,
        "eo": eo_post,
    }

    # --------------------------
    # Plots: performance & fairness
    # --------------------------
    print(">>> Creating graphs...")
    plot_performance(results_for_plots, filename="performance_comparison.png")
    plot_fairness(results_for_plots, filename="fairness_comparison.png")
    print(">>> Graphs saved: performance_comparison.png, fairness_comparison.png")

    # --------------------------
    # Explainability (SHAP & LIME) on baseline – optional
    # --------------------------
    if RUN_SHAP:
        print(">>> Running SHAP (may take some time)...")
        try:
            explain_with_shap(baseline_pipeline, X_train)
        except Exception as e:
            print("[SHAP] Explanation failed:", e)
    else:
        print(">>> SKIPPING SHAP (set RUN_SHAP = True in main.py to enable).")

    if RUN_LIME:
        print(">>> Running LIME (may take some time)...")
        try:
            explain_with_lime(baseline_pipeline, X_train, X_test)
        except Exception as e:
            print("[LIME] Explanation failed:", e)
    else:
        print(">>> SKIPPING LIME (set RUN_LIME = True in main.py to enable).")

    # --------------------------
    # Probabilistic bias analysis (simple Bayesian-style via frequencies)
    # --------------------------
    print(">>> Running probabilistic bias analysis...")
    try:
        prob_df = build_probabilistic_model(X_train, y_train, A_train)
        analyze_bias_with_prob_model(prob_df)
    except Exception as e:
        print("[Prob-Model] Probabilistic analysis failed:", e)

    print(">>> Pipeline finished successfully.")


if __name__ == "__main__":
    main()
