import torch
import torch.nn as nn


class TransformerSorter(nn.Module):

    def __init__(self, max_len=8,
                 d_model=64,
                 nhead=4,
                 num_layers=2):

        super().__init__()

        self.max_len = max_len

        self.embedding = nn.Linear(1, d_model)

        # Learnable positional encoding
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_len, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,
            dropout=0.1
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_layer = nn.Linear(d_model, max_len)

    def forward(self, x, src_key_padding_mask=None):

        # x shape: (batch, seq_len)
        x = x.unsqueeze(-1)

        x = self.embedding(x)

        seq_len = x.size(1)

        x = x + self.pos_embedding[:, :seq_len, :]

        x = self.transformer(
            x,
            src_key_padding_mask=src_key_padding_mask
        )

        logits = self.output_layer(x)

        return logits


# ----------------------------
# Helper functions
# ----------------------------

def load_model(path="transformer_sorter.pth"):

    model = TransformerSorter(max_len=8)

    model.load_state_dict(
        torch.load(path, map_location="cpu")
    )

    model.eval()

    return model


def predict_permutation(model, arr):

    with torch.no_grad():
        x = torch.tensor(arr,
                         dtype=torch.float32).unsqueeze(0)

        logits = model(x)

        perm = torch.argmax(logits, dim=2)

        return perm[0].numpy()