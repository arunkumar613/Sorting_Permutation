import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def build_final_panel(
    same_metrics,
    gen_metrics,
    same_conf_matrix,
    gen_conf_matrix
):

    os.makedirs("results/final_panel", exist_ok=True)

    fig = plt.figure(figsize=(18, 10))

    # =============================
    # 1️⃣ SAME-LENGTH HEATMAP
    # =============================
    ax1 = plt.subplot(2, 3, 1)
    sns.heatmap(same_conf_matrix,
                cmap="viridis",
                ax=ax1)
    ax1.set_title("Same-Length Confusion Heatmap")
    ax1.set_xlabel("Predicted Rank")
    ax1.set_ylabel("True Rank")

    # =============================
    # 2️⃣ GENERALIZATION HEATMAP
    # =============================
    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(gen_conf_matrix,
                cmap="viridis",
                ax=ax2)
    ax2.set_title("Generalization Confusion Heatmap")
    ax2.set_xlabel("Predicted Rank")
    ax2.set_ylabel("True Rank")

    # =============================
    # 3️⃣ ACCURACY COMPARISON
    # =============================
    ax3 = plt.subplot(2, 3, 3)
    labels = ["Same-Length", "Generalization"]
    acc_values = [
        same_metrics["model_acc"],
        gen_metrics["model_acc"]
    ]

    ax3.bar(labels, acc_values, color=["green", "red"])
    ax3.set_ylim(0, 1)
    ax3.set_title("Transformer Full Accuracy")

    # =============================
    # 4️⃣ KENDALL TAU COMPARISON
    # =============================
    ax4 = plt.subplot(2, 3, 4)
    tau_values = [
        same_metrics["kendall"],
        gen_metrics["kendall"]
    ]

    ax4.bar(labels, tau_values, color=["blue", "orange"])
    ax4.set_ylim(0, 1)
    ax4.set_title("Average Kendall Tau")

    # =============================
    # 5️⃣ SPEED COMPARISON
    # =============================
    ax5 = plt.subplot(2, 3, 5)
    speed_values = [
        same_metrics["model_time"],
        gen_metrics["model_time"]
    ]

    ax5.bar(labels, speed_values, color=["purple", "brown"])
    ax5.set_title("Avg Transformer Inference Time (s)")

    plt.tight_layout()
    plt.savefig("results/final_panel/final_research_panel.png")
    plt.show()