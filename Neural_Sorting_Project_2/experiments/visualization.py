import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

sns.set(style="darkgrid")

def plot_dashboard(classical_acc, model_acc, elem_acc,
                   kendall_scores, rank_errors,
                   classical_times, model_times):

    # Ensure folder exists
    os.makedirs("results/plots", exist_ok=True)

    plt.figure(figsize=(18, 10))

    # 1️⃣ Accuracy Comparison
    plt.subplot(2, 3, 1)
    plt.bar(["Classical", "Transformer"],
            [classical_acc, model_acc],
            color=["royalblue", "orange"])
    plt.title("Full Sequence Accuracy")
    plt.ylim(0, 1)

    # 2️⃣ Element-wise Accuracy
    plt.subplot(2, 3, 2)
    plt.bar(["Transformer"], [elem_acc],
            color=["green"])
    plt.title("Element-wise Accuracy")
    plt.ylim(0, 1)

    # 3️⃣ Kendall Tau Histogram
    plt.subplot(2, 3, 3)
    plt.hist(kendall_scores, bins=20,
             color="purple", alpha=0.7)
    plt.title("Kendall Tau Distribution")
    plt.xlabel("Tau Score")

    # 4️⃣ Rank Error Histogram
    plt.subplot(2, 3, 4)
    plt.hist(rank_errors, bins=20,
             color="red", alpha=0.7)
    plt.title("Rank Error Distribution")
    plt.xlabel("Absolute Rank Error")

    # 5️⃣ Speed Comparison
    plt.subplot(2, 3, 5)
    plt.plot(classical_times,
             label="Classical",
             color="blue")
    plt.plot(model_times,
             label="Transformer",
             color="orange")
    plt.title("Inference Time Comparison")
    plt.legend()

    # 6️⃣ Summary Text Panel
    plt.subplot(2, 3, 6)
    plt.axis("off")

    summary_text = f"""
    SUMMARY

    Classical Accuracy: {classical_acc:.2f}
    Transformer Accuracy: {model_acc:.2f}

    Element-wise Accuracy: {elem_acc:.2f}

    Avg Kendall Tau: {np.mean(kendall_scores):.2f}

    Avg Classical Time: {np.mean(classical_times):.6f}s
    Avg Model Time: {np.mean(model_times):.6f}s
    """

    plt.text(0.1, 0.5, summary_text, fontsize=12)

    plt.tight_layout()

    plt.savefig("results/plots/dashboard.png")
    plt.show()