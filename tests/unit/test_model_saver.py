import json
from types import SimpleNamespace
from typing import cast

import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger
from mlflow import MlflowClient, MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
import pytest
from pytest_mock import MockerFixture
import torch

from lit_mlflow.model_parameter_resolver import ModelParameterResolver
from lit_mlflow.model_saver import ModelSaver
from lit_mlflow.model_signature import ModelSignature


def test_resolve_model_signature_describes_all_inputs_and_outputs() -> None:
    saver = ModelSaver(ModelParameterResolver())
    inputs = (torch.zeros(4, 2), torch.zeros(4, 3, dtype=torch.int64))
    outputs = torch.zeros(4, 1)

    signature = saver.resolve_model_signature(inputs, outputs)

    assert isinstance(signature, ModelSignature)
    assert json.loads(signature.to_dict()["inputs"] or "null") == [
        {"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 2]}, "name": "input_0"},
        {"type": "tensor", "tensor-spec": {"dtype": "int64", "shape": [-1, 3]}, "name": "input_1"},
    ]
    assert json.loads(signature.to_dict()["outputs"] or "null") == [
        {"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 1]}}
    ]
    assert saver.resolve_model_signature(None, outputs) is None


def test_resolve_model_signature_rejects_non_tensor_output() -> None:
    saver = ModelSaver(ModelParameterResolver())

    with pytest.raises(ValueError, match="Model output"):
        saver.resolve_model_signature((torch.ones(1, 2),), {"prediction": torch.ones(1, 1)})


def test_save_exports_pickle_with_signature(mocker: MockerFixture, saver_model: pl.LightningModule) -> None:
    resolver = ModelParameterResolver()
    resolver.input_example = (torch.ones(3, 2),)
    saver = ModelSaver(resolver)
    model = saver_model
    model.train()
    model.get_submodule("layer").eval()
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-122", _tracking_uri="file:///tmp/mlruns"))
    client_mock = mocker.Mock()
    save_model = mocker.patch("mlflow.pytorch.save_model")

    saver.save(logger, cast(MlflowClient, client_mock), model, "pickle")

    call = save_model.call_args.kwargs
    assert call["serialization_format"] == "pickle"
    assert call["signature"] is not None
    assert call["input_example"].shape == (3, 2)
    assert model.training
    assert not model.get_submodule("layer").training


def test_save_exports_pt2_and_restores_training_modes(mocker: MockerFixture, saver_model: pl.LightningModule) -> None:
    resolver = ModelParameterResolver()
    resolver.input_example = (torch.ones(3, 2),)
    saver = ModelSaver(resolver)
    model = saver_model
    model.train()
    model.get_submodule("layer").eval()
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-123", _tracking_uri="file:///tmp/mlruns"))
    client_mock = mocker.Mock()
    client_mock.get_run.return_value.info.experiment_id = "experiment-123"
    client_mock.create_logged_model.return_value.model_id = "model-123"
    client = cast(MlflowClient, client_mock)
    save_model = mocker.patch("mlflow.pytorch.save_model")

    model_id = saver.save(logger, client, model, "pt2", step=7)

    call = save_model.call_args.kwargs
    assert call["serialization_format"] == "pt2"
    assert call["signature"] is not None
    assert call["input_example"].shape == (3, 2)
    assert model.training
    assert not model.get_submodule("layer").training
    assert model_id == "model-123"
    client_mock.log_artifacts.assert_called_once()
    client_mock.create_logged_model.assert_called_once_with(
        experiment_id="experiment-123",
        name="model",
        source_run_id="run-123",
    )
    client_mock.log_model_artifacts.assert_called_once_with(model_id="model-123", local_dir=mocker.ANY)
    client_mock.log_outputs.assert_called_once()
    assert client_mock.log_outputs.call_args.kwargs["models"][0].step == 7
    client_mock.finalize_logged_model.assert_called_once_with(model_id="model-123", status="READY")


def test_save_registers_new_model_version(mocker: MockerFixture, saver_model: pl.LightningModule) -> None:
    saver = ModelSaver(ModelParameterResolver())
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-321", _tracking_uri="file:///tmp/mlruns"))
    client_mock = mocker.Mock()
    client_mock.get_run.return_value.info.experiment_id = "experiment-321"
    client_mock.create_logged_model.return_value.model_id = "model-321"
    client_mock.get_registered_model.side_effect = MlflowException(
        "Registered model not found",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    mocker.patch("mlflow.pytorch.save_model")

    model_id = saver.save(
        logger,
        cast(MlflowClient, client_mock),
        saver_model,
        "pickle",
        log_model_signatures=False,
        registered_model_name="forecasting-model",
        step=11,
    )

    assert model_id == "model-321"
    client_mock.create_registered_model.assert_called_once_with("forecasting-model")
    client_mock.create_model_version.assert_called_once_with(
        name="forecasting-model",
        source="models:/model-321",
        run_id="run-321",
        model_id="model-321",
    )


def test_save_falls_back_to_pickle_after_pt2_export_failure(
    mocker: MockerFixture,
    saver_model: pl.LightningModule,
) -> None:
    resolver = ModelParameterResolver()
    resolver.input_example = (torch.ones(2, 2),)
    saver = ModelSaver(resolver)
    model = saver_model
    model.train()
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-456", _tracking_uri="file:///tmp/mlruns"))
    client_mock = mocker.Mock()
    client = cast(MlflowClient, client_mock)
    save_model = mocker.patch("mlflow.pytorch.save_model", side_effect=[RuntimeError("export failed"), None])

    with pytest.warns(UserWarning, match="PT2 model export failed; falling back to pickle"):
        saver.save(logger, client, model, "pt2")

    assert [call.kwargs["serialization_format"] for call in save_model.call_args_list] == ["pt2", "pickle"]
    assert save_model.call_args_list[1].kwargs["signature"] is not None
    assert save_model.call_args_list[1].kwargs["input_example"].shape == (2, 2)
    assert model.training
    client_mock.log_artifacts.assert_called_once()


def test_save_pickle_without_signatures(mocker: MockerFixture, saver_model: pl.LightningModule) -> None:
    resolver = ModelParameterResolver()
    resolver.input_example = (torch.ones(2, 2),)
    saver = ModelSaver(resolver)
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-457", _tracking_uri="file:///tmp/mlruns"))
    save_model = mocker.patch("mlflow.pytorch.save_model")

    saver.save(logger, cast(MlflowClient, mocker.Mock()), saver_model, "pickle", log_model_signatures=False)

    assert save_model.call_args.kwargs["signature"] is None
    assert save_model.call_args.kwargs["input_example"] is None


def test_save_falls_back_to_pickle_without_captured_input(mocker: MockerFixture) -> None:
    resolver = ModelParameterResolver()
    saver = ModelSaver(resolver)
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-789", _tracking_uri="file:///tmp/mlruns"))
    client = cast(MlflowClient, mocker.Mock())
    save_model = mocker.patch("mlflow.pytorch.save_model")

    with pytest.warns(UserWarning, match="PT2 export requires a captured tensor input"):
        saver.save(logger, client, pl.LightningModule(), "pt2")

    assert save_model.call_args.kwargs["serialization_format"] == "pickle"
    assert save_model.call_args.kwargs["signature"] is None
    assert save_model.call_args.kwargs["input_example"] is None


def test_save_tolerates_unavailable_logged_model_recorder(
    mocker: MockerFixture,
    saver_model: pl.LightningModule,
) -> None:
    resolver = ModelParameterResolver()
    saver = ModelSaver(resolver)
    logger = cast(MLFlowLogger, SimpleNamespace(run_id="run-790", _tracking_uri="file:///tmp/mlruns"))
    log_artifacts = mocker.Mock()
    client = cast(MlflowClient, SimpleNamespace(log_artifacts=log_artifacts))
    mocker.patch("mlflow.pytorch.save_model")

    with pytest.warns(UserWarning, match="Logging model metadata"):
        saver.save(logger, client, saver_model, "pickle", log_model_signatures=False)

    log_artifacts.assert_called_once()
