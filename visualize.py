# visualize.py

import matplotlib.pyplot as plt


def plot_performance(results_dict, filename="performance_comparison.png"):
    """
    results_dict: {
       'baseline': {'perf': {...}},
       'reweighed': {'perf': {...}},
       ...
    }
    Saves a bar chart comparing accuracy, precision, recall, f1.
    """
    methods = list(results_dict.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]

    plt.figure()
    x = range(len(methods))

    width = 0.18
    offsets = [-1.5*width, -0.5*width, 0.5*width, 1.5*width]

    for i, metric in enumerate(metrics):
        values = [results_dict[m]["perf"][metric] for m in methods]
        plt.bar([xx + offsets[i] for xx in x], values, width=width, label=metric)

    plt.xticks(x, methods)
    plt.ylabel("Score")
    plt.title("Model Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    print(f"[PLOT] Saved performance comparison to {filename}")


def plot_fairness(results_dict, filename="fairness_comparison.png"):
    """
    results_dict: {
       'baseline': {'dp': float, 'eo': float},
       'reweighed': {...},
       ...
    }
    Saves a bar chart comparing demographic parity diff and equalized odds diff.
    """
    methods = list(results_dict.keys())
    metrics = ["dp", "eo"]
    metric_names = {
        "dp": "Demographic Parity Diff",
        "eo": "Equalized Odds Diff"
    }

    plt.figure()
    x = range(len(methods))
    width = 0.25
    offsets = [-0.5 * width, 0.5 * width]

    for i, metric in enumerate(metrics):
        values = [results_dict[m][metric] for m in methods]
        plt.bar([xx + offsets[i] for xx in x], values, width=width, label=metric_names[metric])

    plt.xticks(x, methods)
    plt.ylabel("Difference (0 is ideal)")
    plt.title("Fairness Metrics Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    print(f"[PLOT] Saved fairness comparison to {filename}")
