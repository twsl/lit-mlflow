import lightning.pytorch as pl
import pytest
import torch
from torch import Tensor, nn


class SaverModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layer(inputs)


class TwoInputModel(pl.LightningModule):
    def forward(self, features: Tensor, offsets: Tensor) -> Tensor:
        return features + offsets


@pytest.fixture(autouse=True)
def allow_mlflow_file_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")


@pytest.fixture
def saver_model() -> SaverModel:
    return SaverModel()


@pytest.fixture
def two_input_model() -> TwoInputModel:
    return TwoInputModel()
