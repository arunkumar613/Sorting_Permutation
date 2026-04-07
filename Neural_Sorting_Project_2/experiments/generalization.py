import torch
import numpy as np
import time
import pandas as pd
from experiments.heatmap import plot_confusion_heatmap
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from models.transformer_model import TransformerSorter
from algorithms.classical_sort import classical_sort_with_time
from experiments.metrics import (
    full_sequence_accuracy,
    elementwise_accuracy,
    kendall_scores,
    rank_error
)
from experiments.visualization import plot_dashboard


# ---------------------------
# Dataset for specific length
# ---------------------------

class LengthSpecificDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples=5000,
                 min_len=3, max_len=5):

        self.samples = []

        for _ in range(num_samples):
            seq_len = np.random.randint(min_len, max_len + 1)
            arr = np.random.rand(seq_len)
            perm = np.argsort(arr)

            self.samples.append((
                torch.tensor(arr, dtype=torch.float32),
                torch.tensor(perm, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    inputs, targets = zip(*batch)
    padded_inputs = pad_sequence(inputs, batch_first=True)
    padded_targets = pad_sequence(targets,
                                  batch_first=True,
                                  padding_value=-1)
    return padded_inputs, padded_targets


# ---------------------------
# Train on short sequences
# ---------------------------

def train_on_short_lengths():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = LengthSpecificDataset(
        num_samples=10000,
        min_len=3,
        max_len=5
    )

    loader = DataLoader(dataset,
                        batch_size=64,
                        shuffle=True,
                        collate_fn=collate_fn)

    model = TransformerSorter(max_len=8).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(30):

        model.train()
        total_acc = 0

        for inputs, targets in loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            mask = targets == -1

            optimizer.zero_grad()

            logits = model(inputs,
                           src_key_padding_mask=mask)

            loss = 0
            batch_size = logits.size(0)

            for i in range(batch_size):
                valid = targets[i] != -1
                loss += torch.nn.functional.cross_entropy(
                    logits[i][valid],
                    targets[i][valid]
                )

            loss = loss / batch_size
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/30 complete")

    torch.save(model.state_dict(),
               "generalization_model.pth")

    print("Short-length model trained & saved.")


# ---------------------------
# Test on longer sequences
# ---------------------------

def test_on_long_lengths():
   

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TransformerSorter(max_len=8).to(device)
    model.load_state_dict(
        torch.load("generalization_model.pth")
    )
    model.eval()

    classical_preds = []
    model_preds = []
    true_perms = []
    classical_times = []
    model_times = []

    for _ in range(300):

        seq_len = np.random.randint(6, 9)
        arr = np.random.rand(seq_len)

        true_perm = np.argsort(arr)

        # Classical
        c_perm, c_time = classical_sort_with_time(arr)

        # Transformer
        start = time.time()
        with torch.no_grad():
            x = torch.tensor(arr,
                             dtype=torch.float32).unsqueeze(0)
            logits = model(x)
            m_perm = torch.argmax(logits, dim=2)[0].numpy()
        end = time.time()

        m_time = end - start
        m_perm = m_perm[:seq_len]

        classical_preds.append(c_perm)
        model_preds.append(m_perm)
        true_perms.append(true_perm)

        classical_times.append(c_time)
        model_times.append(m_time)

    classical_acc = full_sequence_accuracy(
        classical_preds, true_perms)

    model_acc = full_sequence_accuracy(
        model_preds, true_perms)

    elem_acc = elementwise_accuracy(
        model_preds, true_perms)

    kendall = kendall_scores(
        model_preds, true_perms)

    errors = rank_error(
        model_preds, true_perms)

    print("\nGENERALIZATION RESULTS")
    print("Classical Accuracy:", classical_acc)
    print("Transformer Accuracy:", model_acc)
    print("Element-wise Accuracy:", elem_acc)
    print("Average Kendall Tau:", np.mean(kendall))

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
    # Confusion Heatmap (Generalization)
    # =====================

    import os
    os.makedirs("results/plots", exist_ok=True)

    matrix = plot_confusion_heatmap(
        model_preds,
        true_perms,
        max_len=8,
        title="Confusion Heatmap (Generalization Test)",
        save_name="gen_conf"
    )

    np.save("results/plots/gen_conf.npy", matrix)

    plot_confusion_heatmap(
        model_preds,
        true_perms,
        max_len=8,
        title="Confusion Heatmap (Generalization Test)",
        save_name="gen_conf"
    )
    matrix = plot_confusion_heatmap(
        model_preds,
        true_perms,
        max_len=8,
        title="Confusion Heatmap (Generalization Test)",
        save_name="generalization_heatmap.png"
    )

    np.save("results/plots/gen_conf.npy", matrix)    
        
if __name__ == "__main__":
    train_on_short_lengths()
    test_on_long_lengths()