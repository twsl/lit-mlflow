from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

from lightning.fabric.utilities.rank_zero import rank_zero_info, rank_zero_warn
import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger
from mlflow import MlflowClient, MlflowException
from mlflow.models import Model
from mlflow.types import Schema, TensorSpec
from torch import Tensor, inference_mode

from lit_mlflow.model_parameter_resolver import ModelParameterResolver
from lit_mlflow.model_signature import ModelSignature


class ModelSaver:
    def __init__(self, parameter_resolver: ModelParameterResolver) -> None:
        """Initialize saver with the callback's model parameter resolver."""
        self.parameter_resolver = parameter_resolver

    @staticmethod
    def get_tensor_schema(samples: tuple[Tensor, ...], prefix: str) -> Schema:
        """Build an MLflow schema for positional tensor examples."""
        specs = []
        for index, sample in enumerate(samples):
            cpu_sample = sample.detach().cpu()
            specs.append(
                TensorSpec(
                    cpu_sample.numpy().dtype,
                    (-1, *cpu_sample.shape[1:]) if cpu_sample.ndim else (),
                    name=f"{prefix}_{index}" if len(samples) > 1 else None,
                )
            )
        return Schema(specs)

    def resolve_model_signature(
        self,
        input_example: tuple[Tensor, ...] | None,
        output_example: Any = None,
    ) -> ModelSignature | None:
        """Resolve MLflow signature from captured model input and output examples."""
        if input_example is None:
            return None

        outputs = None
        if output_example is not None:
            output_tensors = self.parameter_resolver.get_tensors(output_example, "output")
            outputs = self.get_tensor_schema(output_tensors, "output")
        return ModelSignature(
            inputs=self.get_tensor_schema(input_example, "input"),
            outputs=outputs,
        )

    def save(
        self,
        logger: MLFlowLogger,
        client: MlflowClient,
        pl_module: "pl.LightningModule",
        serialization_format: Literal["pickle", "pt2"],
        log_model_signatures: bool = True,
    ) -> None:
        """Serialize, upload, and register a Lightning model with MLflow.

        Args:
            logger: MLflow logger providing the active run metadata.
            client: MLflow client receiving model artifacts and metadata.
            pl_module: Lightning module to serialize.
            serialization_format: Requested MLflow PyTorch serialization format.
            log_model_signatures: Whether to infer and log model input and output schemas.
        """
        if logger.run_id is None:
            return
        if serialization_format == "pt2" and not log_model_signatures:
            raise ValueError("PT2 serialization requires model signatures.")

        try:
            from mlflow.pytorch import pickle_module as mlflow_pytorch_pickle_module
            from mlflow.pytorch import save_model as mlflow_pytorch_save_model
        except ImportError as exc:
            raise ModuleNotFoundError("Model export requires the 'full' extra: lit-mlflow[full].") from exc

        rank_zero_info("Saving the model and uploading to MLFlow!")
        with tempfile.TemporaryDirectory(prefix="test", dir=Path.cwd()) as tmp_dir:
            local_path = Path(tmp_dir) / "model"
            artifact_path = "model"
            run_id = logger.run_id
            mlflow_model = Model(artifact_path=artifact_path, run_id=run_id)
            selected_format = serialization_format
            if self.parameter_resolver.input_example is None and log_model_signatures:
                self.parameter_resolver.capture_model_example(pl_module)
            if selected_format == "pt2" and self.parameter_resolver.input_example is None:
                rank_zero_warn("PT2 export requires a captured tensor input; falling back to pickle.")
                selected_format = "pickle"

            signature = None
            input_example = None
            training_modes = []
            try:
                if self.parameter_resolver.input_example is not None and log_model_signatures:
                    try:
                        if selected_format == "pt2":
                            self.parameter_resolver.validate_forward(pl_module)
                        model_inputs = tuple(
                            sample.to(pl_module.device) for sample in self.parameter_resolver.input_example
                        )
                        training_modes = [(module, module.training) for module in pl_module.modules()]
                        pl_module.eval()
                        with inference_mode():
                            output_example = pl_module(*model_inputs)

                        signature = self.resolve_model_signature(self.parameter_resolver.input_example, output_example)
                        if (
                            len(model_inputs) == 1
                            and pl_module.device.type == "cpu"
                            and isinstance(output_example, Tensor)
                        ):
                            input_example = model_inputs[0].numpy()
                        else:
                            input_example = model_inputs
                    except Exception as exc:
                        for module, training in training_modes:
                            module.training = training
                        training_modes = []
                        if selected_format == "pt2":
                            raise
                        rank_zero_warn(f"Inferring pickle model signature failed; saving without it. Reason: {exc}")

                mlflow_pytorch_save_model(
                    pytorch_model=pl_module,
                    path=local_path,
                    conda_env=None,
                    mlflow_model=mlflow_model,
                    code_paths=None,
                    pickle_module=mlflow_pytorch_pickle_module,
                    serialization_format=selected_format,
                    signature=signature,
                    input_example=input_example,
                    extra_files=None,
                    pip_requirements=None,
                    extra_pip_requirements=None,
                )
            except Exception as exc:
                if selected_format != "pt2":
                    raise
                rank_zero_warn(f"PT2 model export failed; falling back to pickle. Reason: {exc}")
                for module, training in training_modes:
                    module.training = training
                training_modes = []
                shutil.rmtree(local_path, ignore_errors=True)
                selected_format = "pickle"
                mlflow_model = Model(artifact_path=artifact_path, run_id=run_id)
                mlflow_pytorch_save_model(
                    pytorch_model=pl_module,
                    path=local_path,
                    conda_env=None,
                    mlflow_model=mlflow_model,
                    code_paths=None,
                    pickle_module=mlflow_pytorch_pickle_module,
                    serialization_format=selected_format,
                    signature=signature,
                    input_example=input_example,
                    extra_files=None,
                    pip_requirements=None,
                    extra_pip_requirements=None,
                )
            finally:
                for module, training in training_modes:
                    module.training = training

            client.log_artifacts(
                run_id=run_id,
                local_dir=str(local_path),
                artifact_path=artifact_path,
            )
            record_logged_model = getattr(client, "_record_logged_model", None)
            if record_logged_model is None:
                rank_zero_warn(f"Logging model metadata to the tracking server {logger._tracking_uri} has failed")
                return
            try:
                record_logged_model(run_id=run_id, mlflow_model=mlflow_model)
            except MlflowException:
                rank_zero_warn(f"Logging model metadata to the tracking server {logger._tracking_uri} has failed")
