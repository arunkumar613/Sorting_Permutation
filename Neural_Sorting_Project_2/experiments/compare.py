import numpy as np
import time
import pandas as pd
import os

from experiments.heatmap import plot_confusion_heatmap
from algorithms.classical_sort import classical_sort_with_time
from models.transformer_model import load_model, predict_permutation

from experiments.metrics import (
    full_sequence_accuracy,
    elementwise_accuracy,
    kendall_scores,
    rank_error
)

from experiments.visualization import plot_dashboard


NUM_TESTS = 200


def run_experiment():

    model = load_model()

    classical_preds = []
    model_preds = []
    true_perms = []
    classical_times = []
    model_times = []

    for _ in range(NUM_TESTS):

        seq_len = np.random.randint(3, 8)
        arr = np.random.rand(seq_len)

        true_perm = np.argsort(arr)

        # Classical Sorting
        c_perm, c_time = classical_sort_with_time(arr)

        # Transformer Sorting
        start = time.time()
        m_perm = predict_permutation(model, arr)
        end = time.time()

        m_time = end - start
        m_perm = m_perm[:seq_len]

        classical_preds.append(c_perm)
        model_preds.append(m_perm)
        true_perms.append(true_perm)

        classical_times.append(c_time)
        model_times.append(m_time)

    # =====================
    # Metrics
    # =====================

    classical_acc = full_sequence_accuracy(classical_preds, true_perms)
    model_acc = full_sequence_accuracy(model_preds, true_perms)
    elem_acc = elementwise_accuracy(model_preds, true_perms)

    kendall = kendall_scores(model_preds, true_perms)
    errors = rank_error(model_preds, true_perms)

    print("===== RESULTS =====")
    print("Classical Accuracy:", classical_acc)
    print("Transformer Accuracy:", model_acc)
    print("Element-wise Accuracy:", elem_acc)
    print("Average Kendall Tau:", np.mean(kendall))
    print("Average Classical Time:", np.mean(classical_times))
    print("Average Model Time:", np.mean(model_times))

    # =====================
    # Save Metrics
    # =====================

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame({
        "kendall_tau": kendall,
        "classical_time": classical_times,
        "model_time": model_times
    })
    df.to_csv("results/metrics.csv", index=False)

    # =====================
    # Dashboard
    # =====================

    plot_dashboard(
        classical_acc,
        model_acc,
        elem_acc,
        kendall,
        errors,
        classical_times,
        model_times
    )

    # =====================
    # Confusion Heatmap
    # =====================

    os.makedirs("results/plots", exist_ok=True)

    matrix = plot_confusion_heatmap(
        model_preds,
        true_perms,
        max_len=8,
        title="Confusion Heatmap (Same-Length Test)",
        save_name="same_conf"
    )

    # Force save matrix for research panel
    np.save("results/plots/same_conf.npy", matrix)


if __name__ == "__main__":
    run_experiment()