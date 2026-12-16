from collections.abc import Iterator
import time

import lightning.pytorch as pl
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
import pytest
from testcontainers.core.container import DockerContainer
import torch
from torch import Tensor, nn


class FakeModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layer(self.dropout(inputs))

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        inputs, targets = batch
        self.layer.eval()
        loss = nn.functional.mse_loss(self(inputs), targets)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class ValidationMetricsModel(FakeModel):
    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        loss = super().training_step(batch, batch_idx)
        self.log("train_step_loss", loss, on_step=True, on_epoch=False)
        self.log("unlogged_loss", loss, on_step=True, logger=False)
        return loss

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        inputs, targets = batch
        loss = nn.functional.mse_loss(self(inputs), targets)
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss


class EarlyStoppingModel(FakeModel):
    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        self.log("val_loss", torch.tensor(1.0, device=self.device), on_step=False, on_epoch=True)


class MultiInputModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, inputs: Tensor, offsets: Tensor) -> Tensor:
        return self.layer(inputs) + offsets

    def training_step(self, batch: tuple[Tensor, Tensor, Tensor], batch_idx: int) -> Tensor:
        inputs, offsets, targets = batch
        return nn.functional.mse_loss(self(inputs, offsets), targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class DictBatchModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        return nn.functional.mse_loss(self(batch["features"]), batch["targets"])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class FailingModel(FakeModel):
    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        raise RuntimeError("simulated training failure")


@pytest.fixture(autouse=True)
def allow_mlflow_file_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def validation_metrics_model() -> ValidationMetricsModel:
    return ValidationMetricsModel()


@pytest.fixture
def early_stopping_model() -> EarlyStoppingModel:
    return EarlyStoppingModel()


@pytest.fixture
def multi_input_model() -> MultiInputModel:
    return MultiInputModel()


@pytest.fixture
def dict_batch_model() -> DictBatchModel:
    return DictBatchModel()


@pytest.fixture
def failing_model() -> FailingModel:
    return FailingModel()


@pytest.fixture(scope="session")
def mlflow_tracking_uri() -> Iterator[str]:
    container = (
        DockerContainer("ghcr.io/mlflow/mlflow:v3.18.0")
        .with_exposed_ports(5000)
        .with_command(
            "mlflow server "
            "--host 0.0.0.0 "
            "--port 5000 "
            "--backend-store-uri sqlite:////tmp/mlflow.db "
            "--artifacts-destination file:///tmp/mlflow-artifacts "
            "--serve-artifacts"
        )
    )

    with container:
        tracking_uri = f"http://{container.get_container_host_ip()}:{container.get_exposed_port(5000)}"
        client = MlflowClient(tracking_uri=tracking_uri)
        deadline = time.monotonic() + 60
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                client.search_experiments(max_results=1)
                break
            except (MlflowException, OSError) as exc:
                last_error = exc
                time.sleep(0.5)
        else:
            raise RuntimeError(f"MLflow container did not become ready at {tracking_uri}") from last_error

        yield tracking_uri
