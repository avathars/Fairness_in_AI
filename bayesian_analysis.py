# bayesian_analysis.py

import pandas as pd


def build_probabilistic_model(X, y, A, max_samples=5000):
    """
    Build a simple probabilistic model based on empirical frequencies.
    - estimates P(income=1 | sex)
    - and P(income=1 | sex, race) if race exists
    """

    print("\n[Prob-Model] Building empirical probabilistic model...")

    df = X.copy()
    df["income"] = y.values
    df["A"] = A.values

    if len(df) > max_samples:
        df = df.sample(max_samples, random_state=42)

    # Make sure income is numeric (0/1) for mean()
    df["income"] = pd.to_numeric(df["income"], errors="coerce").fillna(0).astype("int64")

    return df


def analyze_bias_with_prob_model(df):
    """
    Analyze bias using simple conditional probabilities:
      - P(income=1 | sex)
      - P(income=1 | sex, race) if race exists
    """

    print("\n[Prob-Model] Probabilistic bias analysis:")

    if "income" not in df.columns:
        print("  No 'income' column in data. Skipping analysis.")
        return

    # --------- P(income=1 | sex) ----------
    if "sex" in df.columns:
        print("\n  P(income=1 | sex = *):")
        # groupby on sex, take mean of numeric income (0/1)
        probs_sex = df.groupby("sex")["income"].mean()
        for grp, p in probs_sex.items():
            print(f"    sex = {str(grp):10s} -> P(income=1) = {p:.4f}")
    else:
        print("  No 'sex' column. Can't compute P(income | sex).")

    # --------- P(income=1 | sex, race) ----------
    if "sex" in df.columns and "race" in df.columns:
        print("\n  P(income=1 | sex, race):")
        probs_intersection = df.groupby(["sex", "race"])["income"].mean()
        for (sex, race), p in probs_intersection.items():
            print(f"    sex = {str(sex):10s}, race = {str(race):15s} -> P(income=1) = {p:.4f}")
    else:
        print("\n  'race' not available or 'sex' missing; skipping intersectional (sex, race) analysis.")

    print("\n[Prob-Model] Analysis complete.")


if __name__ == "__main__":
    print("This module is meant to be used via main.py, not run directly.")
