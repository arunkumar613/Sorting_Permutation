import matplotlib.pyplot as plt
import os

def plot_training_curves(train_losses, val_losses,
                         train_accs, val_accs):

    os.makedirs("results/training_curves", exist_ok=True)

    # Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/training_curves/loss_curve.png")
    plt.close()

    # Accuracy Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Validation Accuracy")
    plt.title("Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/training_curves/accuracy_curve.png")
    plt.close()