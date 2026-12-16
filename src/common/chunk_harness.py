# %%
import dataclasses
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import torch
from rapidfuzz.distance import Levenshtein
from torch import nn
from torch.nn import LazyConv1d
from torch.utils.data import Subset, random_split
from tqdm import tqdm

from common.chunk_dataset import ChunkDataset
from common.losses import Losses
from vendor import bonito_download
from vendor.early_stopping import EarlyStopping

type ChunkDataPoint = tuple[
    torch.Tensor,  # x
    torch.Tensor,  # y
    torch.Tensor,  # target lengths
]



@dataclasses.dataclass
class ChunkHarness:
    train_loader: torch.utils.data.DataLoader
    val_loader: torch.utils.data.DataLoader
    test_loader: torch.utils.data.DataLoader
    model: torch.nn.Module
    create_model: Callable[[], nn.Module]
    criterion: torch.nn.Module
    early_stopping: EarlyStopping
    optimizer: torch.optim.Optimizer

    @staticmethod
    def create_chunk(
        *,
        split_ratios: list[float],
        dataset_size: int,
        create_model: Callable[[], nn.Module],
        batch_size: int,
        checkpoint_save_path: str,
        dataset_sample_seed: int | None = None,
        lr: float = 0.0005,
        chunks_path: Path,
    ):
        # create the model. NB: We create it here
        # so that we can pass it to the optimizer.
        model = create_model()

        # create the criterion and optimizer
        criterion = nn.CTCLoss(blank=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # create the early stopping
        early_stopping = EarlyStopping(
            patience=10,
            path=checkpoint_save_path,
            verbose=False,
        )

        # initialize the dataset.
        # NB: This uses `ChunkDataset` but it does not actually
        # use the tri_split method from it.
        dataset = ChunkDataset.full_from_path(chunks_path)

        # sample indices
        indices = torch.randperm(
            len(dataset),
            generator=torch.Generator().manual_seed(dataset_sample_seed)
            if dataset_sample_seed is not None
            else None,
        )[:dataset_size].tolist()

        # create loarders.
        train_loader, val_loader, test_loader = (
            torch.utils.data.DataLoader(
                d,
                batch_size=batch_size,
                shuffle=shuffle,
                pin_memory=True,
            )
            for (d, shuffle) in zip(
                random_split(
                    Subset(dataset, indices),
                    split_ratios,
                    generator=torch.Generator().manual_seed(dataset_sample_seed + 1)
                    if dataset_sample_seed is not None
                    else None,
                ),
                [True, False, False],
            )
        )

        return ChunkHarness(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            model=model,
            create_model=create_model,
            criterion=criterion,
            early_stopping=early_stopping,
            optimizer=optimizer
        )



    def all_data_points(self) -> Iterator[ChunkDataPoint]:
        yield from self.train_loader.dataset
        yield from self.val_loader.dataset
        yield from self.test_loader.dataset

    def log_dataset_size(self) -> None:
        """
        Logs the size of the dataset to the console.
        """
        print(
            f"Dataset sizes train = {len(self.train_loader.dataset)}, "  # ty: ignore[invalid-argument-type]
            f"val = {len(self.val_loader.dataset)}, "  # ty: ignore[invalid-argument-type]
            f"test = {len(self.test_loader.dataset)}"  # ty: ignore[invalid-argument-type]
        )

    @staticmethod
    def decode_sequence(seq: torch.Tensor) -> str:
        """
        Decodes a sequence of integers into a string of characters. NB: The sequence must be already
        collapsed and have no blank tokens. The sequence is expected to be a 1D tensor of integers.
        """
        return "".join("-ACGT"[i] for i in seq.tolist())

    def train(self, epochs: int) -> Losses:
        """
        Trains the model, returns a 2D array with size (epochs, 2)
        where first row is train loss and second row is validation loss
        """
        train_losses = []
        val_losses = []

        for epoch in tqdm(range(epochs), position=0):
            ### TRAINING
            self.model.train()
            total_loss = 0

            for x, y, target_lengths in tqdm(self.train_loader, position=1):
                self.optimizer.zero_grad()

                x = x.to("cuda")
                y = y.to("cuda")

                # Forward pass
                y_ = self.model(x)

                # CTC expects inputs in the shape (length, batches, # of classes)
                log_probs = y_.permute(2, 0, 1).log_softmax(dim=2)

                # input lengths are the number of timesteps per each sample, which
                # is the same for all the samples
                input_lengths = torch.full(
                    (x.shape[0],),
                    y_.shape[2],
                    dtype=torch.long,
                )

                loss = self.criterion(log_probs, y, input_lengths, target_lengths)

                loss.backward()

                # gradient clipping
                # check there are not parameters with infinite or NaN values
                for name, param in self.model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        raise RuntimeError(
                            f"Non-finite gradient in {name}, loss = {loss.item():.4f}"
                        )

                # Actually Clip the Gradients.
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0, error_if_nonfinite=True
                )

                self.optimizer.step()

                total_loss += loss.item() * x.shape[0]

            train_losses.append(total_loss / len(self.train_loader.dataset))  # ty: ignore[invalid-argument-type]

            ### EVALUATION
            self.model.eval()
            total_loss = 0

            with torch.inference_mode():
                if len(self.val_loader.dataset) == 0:  # ty: ignore[invalid-argument-type]
                    continue

                for x, y, target_lengths in self.val_loader:
                    x = x.to("cuda")
                    y = y.to("cuda")

                    # Forward pass
                    y_ = self.model(x)

                    # CTC expects inputs in the shape (length, batches, # of classes)
                    log_probs = y_.permute(2, 0, 1).log_softmax(dim=2)

                    # input lengths are the number of timesteps per each sample, which
                    # is the same for all the samples
                    input_lengths = torch.full(
                        (x.shape[0],),
                        y_.shape[2],
                        dtype=torch.long,
                    )

                    loss = self.criterion(log_probs, y, input_lengths, target_lengths)

                    total_loss += loss.item() * x.shape[0]

            validation_loss = total_loss / len(self.val_loader.dataset)  # ty: ignore[invalid-argument-type]
            val_losses.append(validation_loss)

            self.early_stopping(validation_loss, self.model)

            if self.early_stopping.early_stop:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        # restore the best model as per early stopping
        if (
            self.early_stopping.path is not None
            and Path(self.early_stopping.path).exists()
        ):
            self.model.load_state_dict(torch.load(self.early_stopping.path))

        return Losses(np.array([train_losses, val_losses]))

    def raw_predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predicts the sequence given the input x.
        """
        assert x.ndim == 3, "Input must be a 3D tensor"

        self.model.eval()

        with torch.inference_mode():
            # (Forward pass)
            y_ = self.model(x.to("cuda"))

            # Get the largest logit.
            return  y_.argmax(1).cpu()

    def predict(self, x: torch.Tensor) -> list[str]:
        """
        Predicts the sequence given the input x.
        Returns a list of strings, one for each sample in the batch.
        """
        predictions = self.raw_predict(x)

        decoded_predictions = []

        for i in range(len(x)):
            prediction = predictions[i]

            # collapse consequetive predictions
            # and remove blank tokens
            prediction = torch.unique_consecutive(prediction)
            prediction = prediction[prediction != 0]

            # decode the sequence
            decoded_predictions.append(self.decode_sequence(prediction))

        return decoded_predictions

    def compute_val_cer(self) -> float:
        """
        Computes the CER (Character Error Rate) on the validation set and returns it as a float
        throws if the validation set is empty
        """

        assert len(self.val_loader.dataset) > 0, "Test set is empty"  # ty: ignore[invalid-argument-type]

        # Put model in eval mode
        # TODO: Not sure if this is necessary since
        #       we're using torch.inference_mode() later.
        self.model.eval()

        # cers: list[float] = []
        total_distance = 0
        total_bases = 0

        with torch.inference_mode():
            for x, y, target_lengths in self.val_loader:
                predictions = self.predict(x)

                for predicted, target, length in zip(predictions, y, target_lengths):
                    # decode the sequence and the expected sequence
                    expected = ChunkHarness.decode_sequence(
                        target[: int(length)].cpu(),
                    )

                    # compute the edit distance between the two
                    # sequences.
                    # TODO: Not sure if this is the best way
                    #       we might use a better distance metric in the future.
                    total_distance += Levenshtein.distance(expected, predicted)
                    total_bases += len(expected)

        return total_distance / total_bases

    def sample_random(
        self,
        seed: int | None,
        source: Literal[
            "train",
            "test",
            "val",
        ],
    ) -> ChunkDataPoint:
        """
        Samples a random data point from the specified source.
        """
        loader = {
            "train": self.train_loader,
            "val": self.val_loader,
            "test": self.test_loader,
        }[source]

        if len(loader.dataset) == 0:  # ty: ignore[invalid-argument-type]
            raise ValueError(f"{source} set is empty")

        return loader.dataset[np.random.default_rng(seed).integers(0, len(loader.dataset))]  # ty: ignore[invalid-argument-type]

    def pair_predict(self, point: ChunkDataPoint) -> tuple[str, str]:
        """
        Predicts the sequence given the input x.
        Returns a tuple of (predicted_sequence, expected_sequence)
        """
        x, y, target_lengths = point

        predicted = self.predict(x.unsqueeze(0))[0]
        expected = ChunkHarness.decode_sequence(
            y[: int(target_lengths)].cpu(),
        )

        return predicted, expected

    def restore_model_from_checkpoint(self) -> None:
        """
        Restores the model from the checkpoint if it exists.
        """
        if (
            self.early_stopping.path is not None # we actually have a save path
            and Path(self.early_stopping.path).exists() # the file exists
        ):
            # Recreate the model and load the state dict from the checkpoint.
            self.model = self.create_model()
            self.model.load_state_dict(torch.load(self.early_stopping.path))
            return

        # If we're here, it means that the checkpoint file does not exist.
        raise FileNotFoundError(
            f"Checkpoint file {self.early_stopping.path} does not exist."
        )