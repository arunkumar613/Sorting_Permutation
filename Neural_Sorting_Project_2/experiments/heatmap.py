import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os


# ==========================================================
# 1️⃣ Compute Confusion Matrix (Reusable)
# ==========================================================

def compute_confusion_matrix(pred_perms,
                             true_perms,
                             max_len=8):
    """
    Computes normalized confusion matrix:
    Rows  -> True rank
    Cols  -> Predicted rank
    """

    matrix = np.zeros((max_len, max_len))

    for pred, true in zip(pred_perms, true_perms):

        length = len(true)

        for i in range(length):
            true_rank = int(true[i])
            pred_rank = int(pred[i])

            if true_rank < max_len and pred_rank < max_len:
                matrix[true_rank][pred_rank] += 1

    # Normalize row-wise
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix,
                       row_sums,
                       where=row_sums != 0)

    return matrix


# ==========================================================
# 2️⃣ Plot Confusion Heatmap
# ==========================================================

def plot_confusion_heatmap(pred_perms,
                           true_perms,
                           max_len=8,
                           title="Rank Confusion Heatmap",
                           save_name="conf_matrix"):

    os.makedirs("results/plots", exist_ok=True)

    # Compute matrix
    matrix = compute_confusion_matrix(
        pred_perms,
        true_perms,
        max_len=max_len
    )

    # Save matrix for research panel
    np.save(f"results/plots/{save_name}.npy", matrix)

    # Plot heatmap
    plt.figure(figsize=(8, 6))

    sns.heatmap(matrix,
                annot=False,
                cmap="viridis",
                xticklabels=range(max_len),
                yticklabels=range(max_len))

    plt.xlabel("Predicted Rank")
    plt.ylabel("True Rank")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(f"results/plots/{save_name}.png")
    plt.close()

    return matrix