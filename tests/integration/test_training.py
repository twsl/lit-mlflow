from pathlib import Path
from typing import Literal

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
import mlflow.pytorch
import pytest
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from lit_mlflow import MlFlowAutoCallback


@pytest.mark.parametrize(
    ("serialization_format", "fail_pt2_export", "expected_format"),
    [
        pytest.param("pickle", False, "pickle", id="pickle"),
        pytest.param("pt2", False, "pt2", id="pt2"),
        pytest.param("pt2", True, "pickle", id="pt2-fallback"),
    ],
)
def test_training_logs_to_mlflow(
    tmp_path: Path,
    serialization_format: Literal["pickle", "pt2"],
    fail_pt2_export: bool,
    expected_format: Literal["pickle", "pt2"],
    monkeypatch: pytest.MonkeyPatch,
    fake_model: pl.LightningModule,
) -> None:
    if fail_pt2_export:
        save_model = mlflow.pytorch.save_model

        def fail_pt2_then_save(*args: object, **kwargs: object) -> None:
            if kwargs.get("serialization_format") == "pt2":
                raise RuntimeError("simulated export failure")
            save_model(*args, **kwargs)

        monkeypatch.setattr(mlflow.pytorch, "save_model", fail_pt2_then_save)
    inputs = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    dataloader = DataLoader(TensorDataset(inputs, inputs * 2), batch_size=2)
    logger = MLFlowLogger(
        experiment_name="integration-test",
        tracking_uri=(tmp_path / "mlruns").as_uri(),
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[
            MlFlowAutoCallback(verbose=False, patch_device_monitor=False, serialization_format=serialization_format)
        ],
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        log_every_n_steps=1,
    )

    model = fake_model
    if fail_pt2_export:
        with pytest.warns(UserWarning, match="PT2 model export failed; falling back to pickle"):
            trainer.fit(model, train_dataloaders=dataloader)
    else:
        trainer.fit(model, train_dataloaders=dataloader)

    assert model.training
    assert not model.get_submodule("layer").training
    run = logger.experiment.get_run(logger.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["epochs"] == "1"
    assert run.data.tags["accelerator"] == "cpu"
    assert run.data.tags["numCpus"] == "1"
    assert run.data.tags["environment.distributed"] == "false"
    assert run.data.tags["environment.strategy"] == "SingleDeviceStrategy"
    assert run.data.tags["environment.num_nodes"] == "1"
    assert run.data.tags["environment.num_devices_per_node"] == "1"
    assert run.data.tags["environment.world_size"] == "1"
    assert [item.dataset.name for item in run.inputs.dataset_inputs] == ["TensorDataset"]
    assert "numGpus" not in run.data.tags
    assert "numMpsDevices" not in run.data.tags
    assert "numTpus" not in run.data.tags
    assert "train_loss" in run.data.metrics
    metric_history = logger.experiment.get_metric_history(logger.run_id, "train_loss")
    assert len(metric_history) == 1
    assert metric_history[0].step == trainer.global_step - 1
    artifacts = logger.experiment.list_artifacts(logger.run_id, "model")
    artifact_names = {Path(artifact.path).name for artifact in artifacts}
    assert "MLmodel" in artifact_names
    assert "input_example.json" in artifact_names
    if serialization_format == "pt2":
        data_artifacts = logger.experiment.list_artifacts(logger.run_id, "model/data")
        expected_suffix = ".pt2" if expected_format == "pt2" else ".pth"
        unexpected_suffix = ".pth" if expected_format == "pt2" else ".pt2"
        assert any(artifact.path.endswith(expected_suffix) for artifact in data_artifacts)
        assert not any(artifact.path.endswith(unexpected_suffix) for artifact in data_artifacts)
    model_path = logger.experiment.download_artifacts(logger.run_id, "model")
    assert mlflow.models.Model.load(Path(model_path) / "MLmodel").signature is not None
    loaded_model = mlflow.pytorch.load_model(model_path)
    model.eval()
    if expected_format == "pickle":
        loaded_model.eval()
    torch.testing.assert_close(loaded_model(inputs[:3]), model(inputs[:3]))
    if expected_format == "pt2":
        pyfunc_model = mlflow.pyfunc.load_model(model_path)
        torch.testing.assert_close(torch.as_tensor(pyfunc_model.predict(inputs[:3].numpy())), model(inputs[:3]))


def test_training_logs_to_mlflow_container(
    tmp_path: Path,
    mlflow_tracking_uri: str,
    fake_model: pl.LightningModule,
) -> None:
    inputs = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    dataloader = DataLoader(TensorDataset(inputs, inputs * 2), batch_size=2)
    logger = MLFlowLogger(
        experiment_name="container-integration-test",
        tracking_uri=mlflow_tracking_uri,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[MlFlowAutoCallback(verbose=False, patch_device_monitor=False)],
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        log_every_n_steps=1,
    )

    trainer.fit(fake_model, train_dataloaders=dataloader)

    run = logger.experiment.get_run(logger.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["epochs"] == "1"
    assert run.data.tags["accelerator"] == "cpu"
    assert run.data.tags["environment.strategy"] == "SingleDeviceStrategy"
    assert [item.dataset.name for item in run.inputs.dataset_inputs] == ["TensorDataset"]
    assert "train_loss" in run.data.metrics
    assert len(logger.experiment.get_metric_history(logger.run_id, "train_loss")) == 1
    root_artifacts = logger.experiment.list_artifacts(logger.run_id)
    assert {Path(artifact.path).name for artifact in root_artifacts} >= {"model", "model_summary.txt"}
    model_artifacts = logger.experiment.list_artifacts(logger.run_id, "model")
    assert {Path(artifact.path).name for artifact in model_artifacts} >= {"MLmodel", "input_example.json"}
    model_path = logger.experiment.download_artifacts(logger.run_id, "model")
    assert mlflow.models.Model.load(Path(model_path) / "MLmodel").signature is not None
    loaded_model = mlflow.pytorch.load_model(model_path)
    fake_model.eval()
    loaded_model.eval()
    torch.testing.assert_close(loaded_model(inputs[:3]), fake_model(inputs[:3]))


def collate_dict_batch(batch: list[tuple[Tensor, Tensor]]) -> dict[str, Tensor]:
    return {
        "features": torch.stack([item[0] for item in batch]),
        "targets": torch.stack([item[1] for item in batch]),
    }


def test_pt2_export_with_dict_batches_and_variable_batch_shapes(
    tmp_path: Path,
    dict_batch_model: pl.LightningModule,
) -> None:
    features = torch.arange(14, dtype=torch.float32).reshape(7, 2) / 10
    targets = features.sum(dim=1, keepdim=True)
    dataloader = DataLoader(TensorDataset(features, targets), batch_size=4, collate_fn=collate_dict_batch)
    logger = MLFlowLogger(
        experiment_name="dict-batch-test",
        tracking_uri=(tmp_path / "mlruns").as_uri(),
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    callback = MlFlowAutoCallback(
        patch_device_monitor=False,
        serialization_format="pt2",
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[callback],
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    model = dict_batch_model

    trainer.fit(model, train_dataloaders=dataloader)

    model_path = logger.experiment.download_artifacts(logger.run_id, "model")
    loaded_model = mlflow.pytorch.load_model(model_path)
    model.eval()
    for batch in (features[:5], features[:1]):
        torch.testing.assert_close(loaded_model(batch), model(batch))

    pyfunc_model = mlflow.pyfunc.load_model(model_path)
    for batch in (features[:5], features[:1]):
        torch.testing.assert_close(torch.as_tensor(pyfunc_model.predict(batch.numpy())), model(batch))
    assert callback._model_parameter_resolver.input_example is None


def test_pt2_export_with_multiple_inputs(
    tmp_path: Path,
    multi_input_model: pl.LightningModule,
) -> None:
    inputs = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    dataloader = DataLoader(TensorDataset(inputs, inputs + 1, inputs * 2), batch_size=2)
    logger = MLFlowLogger(
        experiment_name="multi-input-test",
        tracking_uri=(tmp_path / "mlruns").as_uri(),
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    callback = MlFlowAutoCallback(
        patch_device_monitor=False,
        serialization_format="pt2",
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[callback],
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    model = multi_input_model

    trainer.fit(model, train_dataloaders=dataloader)

    model_path = logger.experiment.download_artifacts(logger.run_id, "model")
    metadata = mlflow.models.Model.load(Path(model_path) / "MLmodel")
    assert "python_function" not in metadata.flavors
    assert not (Path(model_path) / "input_example.json").exists()
    loaded_model = mlflow.pytorch.load_model(model_path)
    torch.testing.assert_close(loaded_model(inputs[:3], inputs[:3] + 1), model(inputs[:3], inputs[:3] + 1))
    assert callback._model_parameter_resolver.input_example is None


def test_lightning_logger_logs_checkpoints(
    tmp_path: Path,
    fake_model: pl.LightningModule,
) -> None:
    inputs = torch.tensor([[0.0], [1.0]])
    logger = MLFlowLogger(
        experiment_name="checkpoint-test",
        tracking_uri=(tmp_path / "mlruns").as_uri(),
        artifact_location=(tmp_path / "artifacts").as_uri(),
        log_model=True,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[MlFlowAutoCallback(patch_device_monitor=False, log_model=False)],
        default_root_dir=tmp_path,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    trainer.fit(fake_model, train_dataloaders=DataLoader(TensorDataset(inputs, inputs * 2)))

    checkpoint = trainer.checkpoint_callback
    assert isinstance(checkpoint, ModelCheckpoint)
    assert checkpoint.best_model_path
    artifact_path = Path(checkpoint.best_model_path).stem
    artifacts = logger.experiment.list_artifacts(logger.run_id, artifact_path)
    assert any(item.path.endswith(".ckpt") for item in artifacts)


def test_failed_training_marks_run_failed(
    tmp_path: Path,
    failing_model: pl.LightningModule,
) -> None:
    inputs = torch.tensor([[0.0], [1.0]])
    logger = MLFlowLogger(
        experiment_name="failure-test",
        tracking_uri=(tmp_path / "mlruns").as_uri(),
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    callback = MlFlowAutoCallback(patch_device_monitor=False, log_model=False)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=logger,
        callbacks=[callback],
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    with pytest.raises(RuntimeError, match="simulated training failure"):
        trainer.fit(failing_model, train_dataloaders=DataLoader(TensorDataset(inputs, inputs)))

    assert logger.experiment.get_run(logger.run_id).info.status == "FAILED"
    assert callback._model_parameter_resolver.input_example is None
