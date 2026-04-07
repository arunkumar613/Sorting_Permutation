import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

from models.transformer_model import TransformerSorter
from training.train_utils import plot_training_curves


# ------------------------------
# Dataset
# ------------------------------

class SortingDataset(torch.utils.data.Dataset):

    def __init__(self, num_samples=15000,
                 min_len=3, max_len=8):

        self.samples = []
        self.max_len = max_len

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


# ------------------------------
# Accuracy
# ------------------------------

def batch_accuracy(logits, targets):

    preds = torch.argmax(logits, dim=2)

    correct = 0
    total = 0

    for p, t in zip(preds, targets):
        valid = t != -1
        correct += (p[valid] == t[valid]).sum().item()
        total += valid.sum().item()

    return correct / total


# ------------------------------
# Training Loop
# ------------------------------

def train_model(epochs=50):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SortingDataset()

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(dataset,
                                      [train_size, val_size])

    train_loader = DataLoader(train_set,
                              batch_size=64,
                              shuffle=True,
                              collate_fn=collate_fn)

    val_loader = DataLoader(val_set,
                            batch_size=64,
                            shuffle=False,
                            collate_fn=collate_fn)

    model = TransformerSorter(max_len=8).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    scheduler = StepLR(optimizer,
                       step_size=15,
                       gamma=0.5)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_acc = 0

    for epoch in range(epochs):

        # ---- Training ----
        model.train()
        total_loss = 0
        total_acc = 0

        for inputs, targets in train_loader:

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
                loss += F.cross_entropy(
                    logits[i][valid],
                    targets[i][valid]
                )

            loss = loss / batch_size

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += batch_accuracy(logits, targets)

        scheduler.step()

        train_losses.append(total_loss / len(train_loader))
        train_accs.append(total_acc / len(train_loader))

        # ---- Validation ----
        model.eval()
        val_loss = 0
        val_acc = 0

        with torch.no_grad():
            for inputs, targets in val_loader:

                inputs = inputs.to(device)
                targets = targets.to(device)

                mask = targets == -1
                logits = model(inputs,
                               src_key_padding_mask=mask)

                loss = 0
                batch_size = logits.size(0)

                for i in range(batch_size):
                    valid = targets[i] != -1
                    loss += F.cross_entropy(
                        logits[i][valid],
                        targets[i][valid]
                    )

                loss = loss / batch_size

                val_loss += loss.item()
                val_acc += batch_accuracy(logits, targets)

        val_losses.append(val_loss / len(val_loader))
        val_accs.append(val_acc / len(val_loader))

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_losses[-1]:.4f} | "
              f"Val Loss: {val_losses[-1]:.4f}")
        print(f"Train Acc: {train_accs[-1]:.4f} | "
              f"Val Acc: {val_accs[-1]:.4f}")
        print("-" * 50)

        # Save best model
        if val_accs[-1] > best_val_acc:
            best_val_acc = val_accs[-1]
            torch.save(model.state_dict(),
                       "transformer_sorter.pth")

    print("\nTraining Complete.")
    print("Best Validation Accuracy:",
          best_val_acc)

    plot_training_curves(train_losses,
                         val_losses,
                         train_accs,
                         val_accs)