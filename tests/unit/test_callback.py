from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import call

import lightning.pytorch as pl
from lightning.pytorch.accelerators import CPUAccelerator, CUDAAccelerator, MPSAccelerator, XLAAccelerator
from lightning.pytorch.callbacks import DeviceStatsMonitor, EarlyStopping
from lightning.pytorch.callbacks.early_stopping import EarlyStoppingReason
from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.trainer.states import TrainerFn
import mlflow
import mlflow.pytorch
import pytest
from pytest_mock import MockerFixture
import torch

from lit_mlflow import MlFlowAutoCallback


@pytest.mark.parametrize(("verbose", "patch_device_monitor"), [(True, True), (False, False)])
def test_callback_instantiation(verbose: bool, patch_device_monitor: bool) -> None:
    callback = MlFlowAutoCallback(verbose=verbose, patch_device_monitor=patch_device_monitor)

    assert callback.verbose is verbose
    assert callback.patch_device_monitor is patch_device_monitor
    assert callback.serialization_format == "pickle"
    assert callback.log_dataset
    assert callback.log_model
    assert callback.log_model_signatures
    assert callback.registered_model_name is None
    assert callback.client is None
    assert callback._model_saver.parameter_resolver is callback._model_parameter_resolver


def test_pt2_requires_model_signatures() -> None:
    with pytest.raises(ValueError, match="PT2 serialization requires log_model_signatures=True"):
        MlFlowAutoCallback(serialization_format="pt2", log_model_signatures=False)


def test_logger_instantiation(tmp_path: Path) -> None:
    tracking_uri = (tmp_path / "mlruns").as_uri()
    logger = MLFlowLogger(
        experiment_name="unit-test",
        run_name="unit-run",
        tracking_uri=tracking_uri,
        tags={"purpose": "test"},
    )

    assert logger._experiment_name == "unit-test"
    assert logger._run_name == "unit-run"
    assert logger._tracking_uri == tracking_uri
    assert logger.tags == {"purpose": "test"}
    assert MlFlowAutoCallback()._get_logger([logger]) is logger


def test_callback_does_not_relog_epoch_metrics(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    callback.logger = mocker.Mock(spec=MLFlowLogger)
    trainer = mocker.Mock(spec=pl.Trainer)
    trainer.callback_metrics = {"train_loss": torch.tensor(1.0)}
    model = mocker.Mock(spec=pl.LightningModule)

    callback.on_train_epoch_end(trainer, model)

    callback.logger.log_metrics.assert_not_called()


def test_callback_terminates_mlflow_run_on_exception(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    trainer = cast(pl.Trainer, SimpleNamespace(is_global_zero=True))
    model = mocker.Mock(spec=pl.LightningModule)

    callback.teardown(trainer, model, stage=TrainerFn.FITTING)
    callback.on_exception(trainer, model, RuntimeError("interrupted"))

    client.update_run.assert_not_called()
    client.set_terminated.assert_called_once_with(run_id="run-123", status="FAILED")


def test_early_stopping_metrics_use_final_step(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    callback.logger = mocker.Mock(spec=MLFlowLogger)
    early_stopping = EarlyStopping(monitor="val_loss", patience=2)
    early_stopping.stopped_epoch = 5
    early_stopping.best_score = torch.tensor(0.25)
    early_stopping.wait_count = 3
    early_stopping.stopping_reason = EarlyStoppingReason.PATIENCE_EXHAUSTED

    callback._log_early_stop_metrics(early_stopping, step=11)

    callback.logger.log_metrics.assert_called_once_with(
        {
            "stopped_epoch": 5,
            "restored_epoch": 3,
            "best_score": 0.25,
            "wait_count": 3,
            "stopping_reason": 3.0,
        },
        step=11,
    )


def test_early_stopping_metrics_associate_logged_model(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    early_stopping = EarlyStopping(monitor="val_loss", patience=2)
    early_stopping.stopped_epoch = 5
    early_stopping.best_score = torch.tensor(0.25)
    early_stopping.wait_count = 3
    early_stopping.stopping_reason = EarlyStoppingReason.PATIENCE_EXHAUSTED

    callback._log_early_stop_metrics(early_stopping, step=11, model_id="model-123")

    client.log_metric.assert_has_calls(
        [
            call(run_id="run-123", key="stopped_epoch", value=5, step=11, model_id="model-123"),
            call(run_id="run-123", key="restored_epoch", value=3, step=11, model_id="model-123"),
            call(run_id="run-123", key="best_score", value=0.25, step=11, model_id="model-123"),
            call(run_id="run-123", key="wait_count", value=3, step=11, model_id="model-123"),
            call(run_id="run-123", key="stopping_reason", value=3.0, step=11, model_id="model-123"),
        ],
        any_order=True,
    )
    assert client.log_metric.call_count == 5


def test_setup_disables_only_pytorch_autologging(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback(patch_device_monitor=False)
    logger = cast(MLFlowLogger, SimpleNamespace(run_id=None, experiment=mocker.Mock()))
    trainer = cast(pl.Trainer, SimpleNamespace(is_global_zero=True, loggers=[]))
    mocker.patch.object(callback, "_get_logger", return_value=logger)
    mocker.patch.object(callback, "_log_dataset_info")
    disable_all = mocker.patch.object(mlflow, "autolog")
    disable_pytorch = mocker.patch.object(mlflow.pytorch, "autolog")

    callback.setup(trainer, mocker.Mock(spec=pl.LightningModule), stage=TrainerFn.FITTING)

    disable_all.assert_not_called()
    disable_pytorch.assert_called_once_with(disable=True)


def test_setup_rejects_mlflow_autolog_callback(mocker: MockerFixture) -> None:
    autolog_callback_type = type(
        "MlflowAutologCallback",
        (DeviceStatsMonitor,),
        {"__module__": "mlflow.pytorch._lightning_autolog"},
    )
    callback = MlFlowAutoCallback(patch_device_monitor=False)
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, loggers=[], callbacks=[autolog_callback_type()]),
    )
    disable_pytorch = mocker.patch.object(mlflow.pytorch, "autolog")
    get_logger = mocker.patch.object(callback, "_get_logger")

    with pytest.raises(RuntimeError, match="cannot be combined with mlflow.pytorch.autolog"):
        callback.setup(trainer, mocker.Mock(spec=pl.LightningModule), stage=TrainerFn.FITTING)

    disable_pytorch.assert_not_called()
    get_logger.assert_not_called()


@pytest.mark.parametrize(
    ("trainer_fn", "expected_calls"),
    [
        pytest.param(TrainerFn.FITTING, 0, id="fit-validation"),
        pytest.param(TrainerFn.VALIDATING, 1, id="standalone-validation"),
    ],
)
def test_validation_mode_tag_only_applies_to_standalone_validation(
    trainer_fn: TrainerFn,
    expected_calls: int,
    mocker: MockerFixture,
) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, state=SimpleNamespace(fn=trainer_fn)),
    )

    callback.on_validation_start(trainer, mocker.Mock(spec=pl.LightningModule))

    assert client.set_tag.call_count == expected_calls
    if expected_calls:
        client.set_tag.assert_called_once_with(run_id="run-123", key="Mode", value="validating")


def test_log_model_false_skips_capture_and_save(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback(log_model=False)
    callback.logger = cast(
        MLFlowLogger,
        SimpleNamespace(run_id="run-123", experiment=mocker.Mock()),
    )
    trainer = cast(pl.Trainer, SimpleNamespace(is_global_zero=True, callbacks=[]))
    model = mocker.Mock(spec=pl.LightningModule)
    mocker.patch.object(callback, "_log_model_summary")
    save = mocker.patch.object(callback._model_saver, "save")

    callback.on_fit_start(trainer, model)
    callback.on_train_batch_start(trainer, model, torch.ones(2, 1), 0)
    callback.on_train_end(trainer, model)

    assert callback._model_parameter_resolver.input_example is None
    save.assert_not_called()


@pytest.mark.parametrize(
    ("accelerator_type", "accelerator_name", "nickname_count_tag"),
    [
        (CPUAccelerator, "cpu", "numCpus"),
        (CUDAAccelerator, "cuda", "numGpus"),
        (MPSAccelerator, "mps", "numMpsDevices"),
        (XLAAccelerator, "tpu", "numTpus"),
    ],
)
def test_logs_selected_accelerator_device_tags(
    accelerator_type: type[CPUAccelerator] | type[CUDAAccelerator] | type[MPSAccelerator] | type[XLAAccelerator],
    accelerator_name: str,
    nickname_count_tag: str,
    mocker: MockerFixture,
) -> None:
    accelerator = object.__new__(accelerator_type)
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, accelerator=accelerator, num_devices=2, num_nodes=3),
    )

    callback._log_device_tags(trainer)

    assert nickname_count_tag in {tag_call.kwargs["key"] for tag_call in client.set_tag.call_args_list}
    assert client.set_tag.call_args_list[0] == call(
        run_id="run-123",
        key="accelerator",
        value=accelerator_name,
    )
    assert call(run_id="run-123", key=nickname_count_tag, value="6") in client.set_tag.call_args_list


@pytest.mark.parametrize(
    ("world_size", "num_nodes", "num_devices", "strategy_name", "distributed"),
    [
        (1, 1, 1, "SingleDeviceStrategy", "false"),
        (8, 2, 4, "DDPStrategy", "true"),
    ],
)
def test_logs_environment_tags(
    world_size: int,
    num_nodes: int,
    num_devices: int,
    strategy_name: str,
    distributed: str,
    mocker: MockerFixture,
) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    strategy = type(strategy_name, (), {})()
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(
            is_global_zero=True,
            world_size=world_size,
            num_nodes=num_nodes,
            num_devices=num_devices,
            strategy=strategy,
        ),
    )

    callback._log_environment_tags(trainer)

    assert client.set_tag.call_args_list == [
        call(run_id="run-123", key="environment.distributed", value=distributed),
        call(run_id="run-123", key="environment.strategy", value=strategy_name),
        call(run_id="run-123", key="environment.num_nodes", value=str(num_nodes)),
        call(run_id="run-123", key="environment.num_devices_per_node", value=str(num_devices)),
        call(run_id="run-123", key="environment.world_size", value=str(world_size)),
    ]


def test_environment_tags_are_skipped_without_logger_or_on_nonzero_rank(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    trainer = cast(pl.Trainer, SimpleNamespace(is_global_zero=True))

    callback._log_environment_tags(trainer)

    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    callback._log_environment_tags(cast(pl.Trainer, SimpleNamespace(is_global_zero=False)))

    client.set_tag.assert_not_called()


def test_device_tags_are_skipped_without_supported_accelerator_or_logger(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, accelerator=object(), num_devices=2, num_nodes=3),
    )

    callback._log_device_tags(trainer)
    callback.logger = None
    callback._log_device_tags(trainer)

    client.set_tag.assert_not_called()


def test_dataset_info_supports_trainer_dataloader(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    dataset = object()
    dataloader = SimpleNamespace(dataset=dataset)
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, datamodule=None, train_dataloader=dataloader),
    )

    callback._log_dataset_info(trainer, mocker.Mock(spec=pl.LightningModule))

    client.log_inputs.assert_called_once()


def test_dataset_info_warns_for_unsupported_loader(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    client = mocker.Mock()
    callback.logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", experiment=client))
    datamodule = SimpleNamespace(train_dataloader=lambda: ["batch"])
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(is_global_zero=True, datamodule=datamodule),
    )

    with pytest.warns(UserWarning, match="Could not log dataset information"):
        callback._log_dataset_info(trainer, mocker.Mock(spec=pl.LightningModule))

    client.log_inputs.assert_not_called()


def test_device_stats_use_global_step(mocker: MockerFixture) -> None:
    callback = MlFlowAutoCallback()
    monitor = DeviceStatsMonitor(cpu_stats=True)
    logger = SimpleNamespace(group_separator="/", log_metrics=mocker.Mock())
    trainer = cast(
        pl.Trainer,
        SimpleNamespace(
            callbacks=[monitor],
            _logger_connector=SimpleNamespace(should_update_logs=True),
            strategy=SimpleNamespace(root_device=torch.device("cpu")),
            accelerator=SimpleNamespace(get_device_stats=lambda device: {"memory": 1.0}),
            loggers=[logger],
            global_step=7,
            fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(_batches_that_stepped=3)),
        ),
    )

    callback._patch_device_stats_monitor(trainer)
    monitor._get_and_log_device_stats(trainer, "train")

    logger.log_metrics.assert_called_once_with({"system/train/memory": 1.0}, step=7)


def test_pt2_captures_detached_input_once(tmp_path: Path) -> None:
    callback = MlFlowAutoCallback(serialization_format="pt2", input_example_fn=lambda batch: batch["features"])
    callback.logger = MLFlowLogger(tracking_uri=(tmp_path / "mlruns").as_uri())
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False)
    model = pl.LightningModule()
    inputs = torch.tensor([[1.0], [2.0]], requires_grad=True)

    callback.on_train_batch_start(trainer, model, {"features": inputs}, 0)
    inputs.detach().zero_()
    callback.on_train_batch_start(trainer, model, {"features": torch.ones(2, 1)}, 1)

    assert callback._model_parameter_resolver.input_example is not None
    assert not callback._model_parameter_resolver.input_example[0].requires_grad
    torch.testing.assert_close(callback._model_parameter_resolver.input_example[0], torch.tensor([[1.0], [2.0]]))
    callback.on_fit_start(trainer, model)
    assert callback._model_parameter_resolver.input_example is None
    callback.on_train_batch_start(trainer, model, {"features": torch.ones(2, 1)}, 0)
    callback.logger = None
    callback.on_exception(trainer, model, RuntimeError("interrupted"))
    assert callback._model_parameter_resolver.input_example is None


def test_pt2_warns_when_batch_inputs_cannot_be_resolved(tmp_path: Path) -> None:
    callback = MlFlowAutoCallback(serialization_format="pt2")
    callback.logger = MLFlowLogger(tracking_uri=(tmp_path / "mlruns").as_uri())
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False)

    with pytest.warns(UserWarning, match="Could not resolve model inputs automatically"):
        callback.on_train_batch_start(trainer, pl.LightningModule(), {"features": torch.ones(2, 1)}, 0)

    assert callback._model_parameter_resolver.input_example is None


def test_pt2_uses_lightning_example_input(tmp_path: Path) -> None:
    callback = MlFlowAutoCallback(serialization_format="pt2")
    callback.logger = MLFlowLogger(tracking_uri=(tmp_path / "mlruns").as_uri())
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False)
    model = pl.LightningModule()
    model.example_input_array = torch.ones(2, 1)

    callback.on_fit_start(trainer, model)

    assert callback._model_parameter_resolver.input_example is not None
    torch.testing.assert_close(callback._model_parameter_resolver.input_example[0], model.example_input_array)


def test_pt2_without_supported_logger_does_not_inspect_batch() -> None:
    callback = MlFlowAutoCallback(serialization_format="pt2")
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False)

    callback.on_train_batch_start(trainer, pl.LightningModule(), {"features": torch.ones(2, 1)}, 0)

    assert callback._model_parameter_resolver.input_example is None
