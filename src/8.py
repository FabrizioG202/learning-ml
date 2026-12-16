# %%
from pathlib import Path

import torch
from torch import nn

from common.chunk_harness import ChunkHarness
from vendor import bonito_download


class BasecallerModel(nn.Module):
    def __init__(
        self,
        first_cnn_layer: nn.LazyConv1d,
        lstm_hidden_size: int,
        lstm_num_layers: int | None = None,
        second_cnn_layer: nn.LazyConv1d | None = None,
        third_cnn_layer: nn.LazyConv1d | None = None,
    ):
        super().__init__()

        cnn_layers = []
        for conv in (first_cnn_layer, second_cnn_layer, third_cnn_layer):
            if conv is not None:
                cnn_layers.extend(
                    (
                        conv,
                        nn.LazyBatchNorm1d(),
                        nn.SiLU(),  # swish activation function (like the one used in Bonito)
                    )
                )
                cnn_out_channels = conv.out_channels

        self.cnn = nn.Sequential(*cnn_layers)

        self.lstm = None
        if lstm_num_layers is not None:
            self.lstm = nn.LSTM(
                input_size=cnn_out_channels,
                hidden_size=lstm_hidden_size,
                num_layers=lstm_num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=0.1 if lstm_num_layers > 1 else 0.0,
            )

        self.linear = nn.LazyLinear(5)

    def forward(self, x):
        # (BATCH, 1, 5000) -> (8, featurs, time)
        x = self.cnn(x)

        # Put features last for the LSTM and linear layer.
        x = x.transpose(1, 2)

        if self.lstm is not None:
            x, _ = self.lstm(x)

        # (linear already operates on the last dimension (which is the feature))
        x = self.linear(x)

        # Fix the return value to match what we expcect.
        return x.transpose(1, 2)



# %%
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

harness = ChunkHarness.create(
    split_ratios=[0.8, 0.15, 0.05],
    dataset_size=100_000,
    create_model_fn=lambda: BasecallerModel(
        first_cnn_layer=nn.LazyConv1d(
            out_channels=32, kernel_size=5, stride=2, padding=5 // 2
        ),
        second_cnn_layer=nn.LazyConv1d(
            out_channels=64, kernel_size=5, stride=2, padding=5 // 2
        ),
        third_cnn_layer=nn.LazyConv1d(
            out_channels=128, kernel_size=5, stride=1, padding=5 // 2
        ),
        lstm_hidden_size=2,
        lstm_num_layers=None,
    ).to("cuda"),
    batch_size=32,
    checkpoint_save_path=Path("../.models/basecaller_small.pt"),
    chunks_path=bonito_download.download_file(
        Path("../.data"),
        bonito_download.ALL_TRAINING_FILES[1],
    ),
    lr=0.001,
)

# %%
harness.train(epochs=1)
