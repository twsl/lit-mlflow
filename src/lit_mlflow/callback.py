from collections.abc import Callable
import os
from pathlib import Path
import tempfile
from typing import Any, Literal, cast

from lightning import pytorch as pl
from lightning.fabric.accelerators import Accelerator
from lightning.fabric.utilities.rank_zero import rank_zero_info, rank_zero_only, rank_zero_warn
from lightning.pytorch.accelerators import CPUAccelerator, CUDAAccelerator, MPSAccelerator, XLAAccelerator
from lightning.pytorch.callbacks import Callback, DeviceStatsMonitor, EarlyStopping
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.loggers import Logger, MLFlowLogger
from lightning.pytorch.loggers.mlflow import _get_resolve_tags
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.model_summary.model_summary import ModelSummary
from lightning.pytorch.utilities.types import STEP_OUTPUT
import mlflow
from mlflow import MlflowClient, get_run
from mlflow.entities import RunStatus
from mlflow.entities.dataset import Dataset
from mlflow.entities.dataset_input import DatasetInput
from mlflow.entities.input_tag import InputTag
from mlflow.entities.run import Run
from torch import Tensor
from torch.optim import Optimizer

from lit_mlflow.model_parameter_resolver import ModelParameterResolver
from lit_mlflow.model_saver import ModelSaver


class MlFlowAutoCallback(Callback):
    def __init__(
        self,
        verbose: bool = True,
        patch_device_monitor: bool = True,
        serialization_format: Literal["pickle", "pt2"] = "pickle",
        input_example_fn: Callable[[Any], Tensor | tuple[Tensor, ...] | list[Tensor]] | None = None,
        log_dataset: bool = True,
        log_model: bool = True,
        log_model_signatures: bool = True,
        registered_model_name: str | None = None,
        *,
        add_generic_accelerator_tags: bool = False,
    ) -> None:
        """Initialize callback state and supported MLflow logger types.

        Args:
            verbose: Stored verbosity setting; it does not currently change behavior.
            patch_device_monitor: Whether to patch device statistics logging during setup.
            serialization_format: MLflow model serialization format.
            input_example_fn: Select the model's positional tensor inputs from a training batch.
            log_dataset: Whether to log training dataset metadata during fitting.
            log_model: Whether to serialize and upload the final in-memory model. Lightning checkpoint artifacts are
                controlled by ``MLFlowLogger(log_model=...)``.
            log_model_signatures: Whether to infer and log a model signature from captured tensors.
            registered_model_name: Optional registry name for the exported model.
            add_generic_accelerator_tags: Whether to add generic accelerator tags alongside the nickname tags.
        """
        if serialization_format not in ("pickle", "pt2"):
            raise ValueError("serialization_format must be 'pickle' or 'pt2'.")
        if serialization_format == "pt2" and not log_model_signatures:
            raise ValueError("PT2 serialization requires log_model_signatures=True.")
        self.supported_loggers = (MLFlowLogger,)
        self.verbose = verbose
        self.logger: MLFlowLogger | None = None
        self.autologging_disabled = False
        self.patch_device_monitor = patch_device_monitor
        self.serialization_format = serialization_format
        self.log_dataset = log_dataset
        self.log_model = log_model
        self.log_model_signatures = log_model_signatures
        self.registered_model_name = registered_model_name
        self.add_generic_accelerator_tags = add_generic_accelerator_tags
        self._model_parameter_resolver = ModelParameterResolver(input_example_fn)
        self._model_saver = ModelSaver(self._model_parameter_resolver)

    @property
    def client(self) -> MlflowClient | None:
        """Get the selected logger's MLflow client, if a logger is available.

        Returns:
            The MLflow client, or None when no supported logger is selected.
        """
        if self.logger:
            return self.logger.experiment
        return None

    def _get_logger(self, loggers: list[Logger]) -> MLFlowLogger | None:
        """Select the first supported logger and warn about unsupported loggers.

        Args:
            loggers: Loggers registered with the trainer.

        Returns:
            The first supported MLflow logger, or None if none is found.
        """
        if isinstance(loggers, list):
            if len(loggers) == 0:
                rank_zero_warn("Cannot log artifacts because Trainer has no logger.")
                return None
            else:
                rank_zero_info(f" Supported loggers are: {', '.join(str(x.__name__) for x in self.supported_loggers)}")
                for logger in loggers:
                    if isinstance(logger, self.supported_loggers):
                        return logger
                    else:
                        rank_zero_warn(
                            f"{self.__class__.__name__} does not support logging with {logger.__class__.__name__}."
                        )
            return None

    def _prevent_entry(self, trainer: "pl.Trainer") -> bool:
        """Check whether logging should be skipped because of logger or rank state.

        Args:
            trainer: Trainer whose global rank is checked.

        Returns:
            True when no supported logger is selected or the trainer is not rank zero.
        """
        return self.logger is None or not trainer.is_global_zero

    @staticmethod
    def _has_mlflow_autolog_callback(trainer: "pl.Trainer") -> bool:
        """Check whether MLflow has already injected PyTorch autolog callbacks."""
        return any(
            callback.__class__.__module__ == "mlflow.pytorch._lightning_autolog"
            for callback in getattr(trainer, "callbacks", ())
        )

    def _get_optimizer(self, optimizer: LightningOptimizer | Optimizer) -> Optimizer:
        """Unwrap a Lightning optimizer, leaving ordinary optimizers unchanged.

        Args:
            optimizer: Lightning wrapper or underlying optimizer.

        Returns:
            The underlying optimizer.
        """
        return optimizer._optimizer if isinstance(optimizer, LightningOptimizer) else optimizer

    def _get_optimizer_name(self, optimizer: LightningOptimizer | Optimizer) -> str:
        """Get the class name of the underlying optimizer.

        Args:
            optimizer: Lightning wrapper or underlying optimizer.

        Returns:
            The optimizer class name.
        """
        opt = self._get_optimizer(optimizer)
        return opt.__class__.__name__

    def _get_optimizer_defaults(self, optimizer: LightningOptimizer | Optimizer) -> dict[str, Any]:
        """Get the underlying optimizer's default parameters.

        Args:
            optimizer: Lightning wrapper or underlying optimizer.

        Returns:
            The optimizer defaults, or an empty dictionary if unavailable.
        """
        opt = self._get_optimizer(optimizer)
        return opt.defaults if hasattr(opt, "defaults") else {}

    @classmethod
    def _supported_accelerators(cls) -> list[type[Accelerator]]:
        return [CPUAccelerator, CUDAAccelerator, MPSAccelerator, XLAAccelerator]

    @classmethod
    def _supported_accelerator_nicknames(cls) -> dict[str, str]:
        return {
            CPUAccelerator.name(): "Cpu",
            CUDAAccelerator.name(): "Gpu",
            MPSAccelerator.name(): "MpsDevice",
            XLAAccelerator.name(): "Tpu",
        }

    @classmethod
    def _get_accelerator_tags(
        cls,
        accelerator: type[Accelerator],
        prefix: str = "num",
        suffix: str | None = None,
        nick_name_suffix: str | None = "s",
    ) -> tuple[str, str, str]:
        nick_names = cls._supported_accelerator_nicknames()
        accelerator_name = accelerator.name()
        return (
            accelerator_name,
            f"{prefix}{accelerator_name.capitalize()}{suffix or ''}",
            f"{prefix}{nick_names[accelerator_name]}{nick_name_suffix or ''}{suffix or ''}",
        )

    def _log_device_tags(self, trainer: "pl.Trainer") -> None:
        """Log the selected accelerator and total device count as run tags.

        Args:
            trainer: Trainer providing the accelerator and device configuration.
        """
        if self._prevent_entry(trainer) or not self.logger or not self.logger.run_id or self.client is None:
            return

        for accelerator_type in self._supported_accelerators():
            if isinstance(trainer.accelerator, accelerator_type):
                accelerator_name, generic_num_tag, num_tag = self._get_accelerator_tags(accelerator_type)
                total_devices = int(trainer.num_devices) * int(trainer.num_nodes)
                run_id_str = str(self.logger.run_id)
                self.client.set_tag(run_id=run_id_str, key="accelerator", value=accelerator_name)
                self.client.set_tag(run_id=run_id_str, key=num_tag, value=str(total_devices))
                if self.add_generic_accelerator_tags:
                    self.client.set_tag(run_id=run_id_str, key=generic_num_tag, value=str(total_devices))
                return

    def _log_environment_tags(self, trainer: "pl.Trainer") -> None:
        """Log the distributed execution topology as run tags.

        Args:
            trainer: Trainer providing strategy, node, device, and rank configuration.
        """
        if self._prevent_entry(trainer) or not self.logger or not self.logger.run_id or self.client is None:
            return

        run_id = str(self.logger.run_id)
        tags = {
            "environment.distributed": str(trainer.world_size > 1).lower(),
            "environment.strategy": trainer.strategy.__class__.__name__,
            "environment.num_nodes": str(trainer.num_nodes),
            "environment.num_devices_per_node": str(trainer.num_devices),
            "environment.world_size": str(trainer.world_size),
        }
        for key, value in tags.items():
            self.client.set_tag(run_id=run_id, key=key, value=value)

    def _log_early_stop_params(self, early_stop_callback: EarlyStopping) -> None:
        """Log available early stopping configuration and stopped epoch as parameters.

        Args:
            early_stop_callback: Callback providing the values to log.
        """
        if self.logger is None:
            return None

        param_keys = ["monitor", "min_delta", "patience", "mode", "stopping_threshold", "stopping_threshold"]

        params = {p: getattr(early_stop_callback, p) for p in param_keys if hasattr(early_stop_callback, p)}
        self.logger.log_hyperparams(params)

    def _log_early_stop_metrics(
        self,
        early_stop_callback: EarlyStopping,
        step: int | None = None,
        model_id: str | None = None,
    ) -> None:
        """Log early stopping results when training stopped early.

        The restored epoch metric is calculated from the stopped epoch and patience;
        this method does not restore a checkpoint.

        Args:
            early_stop_callback: Callback providing the stopped epoch and metrics.
            step: Final training step associated with the metrics.
            model_id: Optional logged model to associate with the result metrics.
        """
        if self.logger is None:
            return None

        if early_stop_callback is None or early_stop_callback.stopped_epoch == 0:
            return None

        metrics: dict[str, float] = {
            "wait_count": float(early_stop_callback.wait_count),
            "stopped_epoch": early_stop_callback.stopped_epoch,
            "best_score": float(early_stop_callback.best_score),
            "restored_epoch": early_stop_callback.stopped_epoch - max(1, early_stop_callback.patience),
            "stopping_reason": float(early_stop_callback.stopping_reason.value),
        }

        if model_id is not None and self.client is not None and self.logger.run_id is not None:
            for key, value in metrics.items():
                self.client.log_metric(
                    run_id=self.logger.run_id,
                    key=key,
                    value=value,
                    step=step,
                    model_id=model_id,
                )
            return
        self.logger.log_metrics(metrics, step=step)

    def _resolve_early_stopping_callback(self, trainer: "pl.Trainer") -> EarlyStopping | None:
        """Find the first early stopping callback registered with the trainer.

        Args:
            trainer: Trainer whose callbacks are inspected.

        Returns:
            The first early stopping callback, or None if absent.
        """
        if hasattr(trainer, "callbacks"):
            for callback in cast(list[Callback], trainer.callbacks):
                if isinstance(callback, EarlyStopping):
                    return callback
        return None

    def _log_model_summary(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Generate and upload the full-depth model summary as a text artifact.

        Args:
            trainer: Trainer invoking the callback; unused.
            pl_module: Model to summarize.
        """
        summary = str(ModelSummary(pl_module, max_depth=-1))
        if self.logger and self.logger._run_id and self.client:
            with tempfile.TemporaryDirectory(prefix="test", dir=Path.cwd()) as tmp_dir:
                summary_path = Path(tmp_dir) / "model_summary.txt"
                summary_path.write_text(summary, encoding="utf-8")
                self.client.log_artifact(str(self.logger.run_id), str(summary_path))

    def _print_auto_logged_info(self) -> None:
        """Print the run ID, model artifacts, parameters, metrics, and non-MLflow tags."""
        if self.logger and self.logger.run_id and self.client:
            run = get_run(run_id=self.logger.run_id)
            if run:
                artifacts = [f.path for f in self.client.list_artifacts(run.info.run_id, "model")]
                tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
                rank_zero_info(f"run_id: {run.info.run_id}")
                rank_zero_info(f"artifacts: {artifacts}")
                rank_zero_info(f"params: {run.data.params}")
                rank_zero_info(f"metrics: {run.data.metrics}")
                rank_zero_info(f"tags: {tags}")

    def _log_dataset_info(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Log the training dataset and dataloader class names as an MLflow input.

        Args:
            trainer: Trainer providing the data module and training dataloader.
            pl_module: Model passed by the callback hook; unused.
        """
        if self._prevent_entry(trainer) or not self.logger or not self.logger.run_id or self.client is None:
            return

        try:
            datamodule = getattr(trainer, "datamodule", None)
            if datamodule is not None:
                dataloader = datamodule.train_dataloader()
            else:
                dataloader = getattr(trainer, "train_dataloader", None)
                if callable(dataloader):
                    dataloader = dataloader()
            if dataloader is None:
                rank_zero_warn("Could not log dataset information. Reason: training dataloader is unavailable")
                return
            dataset = getattr(dataloader, "dataset", None)
            if dataset is None:
                rank_zero_warn(
                    f"Could not log dataset information. Reason: {type(dataloader).__name__} does not expose a dataset"
                )
                return

            meta_ds = Dataset(
                name=dataset.__class__.__name__,
                digest="",
                source=dataloader.__class__.__name__,
                source_type="",
            )
            ds_input = DatasetInput(
                dataset=meta_ds,
                tags=[InputTag("class", dataset.__class__.__name__)],
            )
            self.client.log_inputs(run_id=self.logger.run_id, datasets=[ds_input])
        except Exception as exc:
            rank_zero_warn(f"Could not log dataset information. Reason: {exc}")

    def _patch_device_stats_monitor(self, trainer: "pl.Trainer") -> None:
        """Patch device monitors to log statistics under system-prefixed metric keys.

        Args:
            trainer: Trainer whose device statistics monitors are patched.
        """

        def _patched_prefix_metric_keys(
            metrics_dict: dict[str, float], prefix: str, separator: str
        ) -> dict[str, float]:
            """Prefix each metric key using the logger's separator.

            Args:
                metrics_dict: Device statistics to rename.
                prefix: Prefix to add to each key.
                separator: Separator between the prefix and original key.

            Returns:
                Device statistics with prefixed keys.
            """
            return {prefix + separator + k: v for k, v in metrics_dict.items()}

        def _patched_get_and_log_device_stats(self, trainer: "pl.Trainer", key: str) -> None:
            """Collect enabled device statistics and log them through each trainer logger.

            Args:
                self: Device statistics monitor receiving the patched method.
                trainer: Trainer providing the device, accelerator, and loggers.
                key: Hook-specific suffix for the system metric prefix.
            """
            if not trainer._logger_connector.should_update_logs:
                return

            device = trainer.strategy.root_device
            if self._cpu_stats is False and device.type == "cpu":
                # cpu stats are disabled
                return

            device_stats = trainer.accelerator.get_device_stats(device)

            if self._cpu_stats and device.type != "cpu":
                # Don't query CPU stats twice if CPU is accelerator
                from lightning.pytorch.accelerators.cpu import get_cpu_stats

                device_stats.update(get_cpu_stats())

            for logger in trainer.loggers:
                separator = logger.group_separator
                prefixed_device_stats = _patched_prefix_metric_keys(device_stats, f"system/{key}", separator)
                logger.log_metrics(prefixed_device_stats, step=trainer.global_step)

        patched = False
        if hasattr(trainer, "callbacks"):
            for callback in cast(list[Callback], trainer.callbacks):
                if isinstance(callback, DeviceStatsMonitor):
                    callback._get_and_log_device_stats = _patched_get_and_log_device_stats.__get__(
                        callback, DeviceStatsMonitor
                    )
                    patched = True
                    rank_zero_info("Lightning device stats monitoring enabled!")

        if not patched:
            rank_zero_info("Lightning device stats monitor has not been added to callbacks!")

    @rank_zero_only
    def setup(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        """Disable MLflow PyTorch autologging and configure callback logging.

        MLflow autolog and this callback cannot share logging ownership. Run lifecycle and checkpoint artifacts remain
        owned by ``MLFlowLogger``. Setup optionally patches device statistics monitors.

        Args:
            trainer: Trainer providing loggers and callbacks.
            pl_module: Model passed to the callback hook; unused.
            stage: Lightning stage invoking setup; unused.
        """
        if self._has_mlflow_autolog_callback(trainer):
            raise RuntimeError(
                "MlFlowAutoCallback cannot be combined with mlflow.pytorch.autolog(); "
                "disable MLflow PyTorch autologging before Trainer.fit()."
            )
        if not self.autologging_disabled:
            rank_zero_info("Starting MLflow logging!")
            rank_zero_info("MLflow PyTorch auto logging disabled!")
            mlflow.pytorch.autolog(disable=True)
            self.autologging_disabled = True

        if trainer.is_global_zero:
            self.logger = None
            self.logger = self._get_logger(trainer.loggers)

        if self.patch_device_monitor:
            self._patch_device_stats_monitor(trainer)

        if not self._prevent_entry(trainer) and self.logger and self.logger.run_id and self.client:
            self.client.update_run(run_id=self.logger.run_id, status=RunStatus.to_string(RunStatus.RUNNING))

    @rank_zero_only
    def teardown(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        """Leave run finalization to Lightning's configured logger.

        Args:
            trainer: Trainer invoking the hook; unused.
            pl_module: Model passed to the callback; unused.
            stage: Lightning stage that has ended; unused.
        """

    def on_fit_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Reset captured inputs and use a Lightning example input when available.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being fitted.
        """
        self._model_parameter_resolver.reset()
        if (
            self.log_model
            and (self.log_model_signatures or self.serialization_format == "pt2")
            and not self._prevent_entry(trainer)
        ):
            self._model_parameter_resolver.capture_model_example(pl_module)

    def on_fit_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when fitting ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being fitted.
        """

    def on_sanity_check_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when the validation sanity check starts.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
        """

    def on_sanity_check_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when the validation sanity check ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
        """

    def on_train_batch_start(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", batch: Any, batch_idx: int
    ) -> None:
        """Capture the first model input when PT2 serialization is enabled.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being trained.
            batch: Current training batch.
            batch_idx: Index of the batch.
        """
        if (
            self.log_model
            and (self.log_model_signatures or self.serialization_format == "pt2")
            and self._model_parameter_resolver.input_example is None
            and not self._prevent_entry(trainer)
        ):
            self._model_parameter_resolver.capture_batch(pl_module, batch)

    def on_train_batch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Do nothing when a training batch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being trained.
            outputs: Output from the training step.
            batch: Current training batch.
            batch_idx: Index of the batch.

        Note:
            When present, ``outputs["loss"]`` is normalized by ``accumulate_grad_batches``.
        """

    def on_train_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a training epoch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being trained.
        """

    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Leave metric logging to Lightning's configured loggers.

        Args:
            trainer: Trainer invoking the hook; unused.
            pl_module: Model being trained; unused.
        """

    def on_validation_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a validation epoch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
        """

    def on_validation_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a validation epoch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
        """

    def on_test_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a test epoch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being tested.
        """

    def on_test_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a test epoch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being tested.
        """

    def on_predict_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a prediction epoch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
        """

    def on_predict_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when a prediction epoch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
        """

    def on_validation_batch_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a validation batch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
            batch: Current validation batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the validation dataloader.
        """

    def on_validation_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a validation batch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
            outputs: Output from the validation step.
            batch: Current validation batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the validation dataloader.
        """

    def on_test_batch_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a test batch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being tested.
            batch: Current test batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the test dataloader.
        """

    def on_test_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a test batch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being tested.
            outputs: Output from the test step.
            batch: Current test batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the test dataloader.
        """

    def on_predict_batch_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a prediction batch begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
            batch: Current prediction batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the prediction dataloader.
        """

    def on_predict_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Do nothing when a prediction batch ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
            outputs: Output from the prediction step.
            batch: Current prediction batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the prediction dataloader.
        """

    @rank_zero_only
    def on_train_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Tag the run for training and log epochs, optimizer defaults, and early stopping settings.

        Args:
            trainer: Trainer providing configuration, optimizers, and callbacks.
            pl_module: Model passed by the callback hook; unused.
        """
        if self._prevent_entry(trainer):
            return None

        if self.logger and self.logger.run_id and self.client:
            run_id = str(self.logger.run_id)

            self.client.set_tag(run_id=run_id, key="Mode", value="training")
            self._log_device_tags(trainer)
            self._log_environment_tags(trainer)
            if self.log_dataset:
                self._log_dataset_info(trainer, pl_module)

            self.client.log_param(run_id=run_id, key="epochs", value=trainer.max_epochs)

            if hasattr(trainer, "optimizers"):
                for i, optimizer in enumerate(trainer.optimizers):
                    self.client.log_param(
                        self.logger.run_id, key=f"optimizer{i}_name", value=self._get_optimizer_name(optimizer)
                    )
                    defaults = self._get_optimizer_defaults(optimizer)
                    for key, value in defaults.items():
                        self.client.log_param(self.logger.run_id, key=f"optimizer{i}_{key}", value=str(value))
                        # self.client.log_param(
                        #     self.logger.run_id, key=f"optimizer{i}_defaults", value=str(optimizer.defaults)
                        # )

            callback = self._resolve_early_stopping_callback(trainer)
            if callback:
                self._log_early_stop_params(callback)

    @rank_zero_only
    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Log early stopping results, the summary, and an optional final in-memory model.

        Lightning checkpoint artifacts remain owned by ``MLFlowLogger``.

        Args:
            trainer: Trainer providing callbacks and the global rank.
            pl_module: Model to summarize and optionally serialize.
        """
        if self._prevent_entry(trainer):
            return None

        callback = self._resolve_early_stopping_callback(trainer)

        self._log_model_summary(trainer, pl_module)

        try:
            model_id = None
            if self.log_model and self.logger and self.logger.run_id and self.client:
                model_id = self._model_saver.save(
                    logger=self.logger,
                    client=self.client,
                    pl_module=pl_module,
                    serialization_format=self.serialization_format,
                    log_model_signatures=self.log_model_signatures,
                    registered_model_name=self.registered_model_name,
                    step=trainer.global_step,
                )
        finally:
            if callback:
                self._log_early_stop_metrics(callback, step=trainer.global_step, model_id=model_id)
            self._model_parameter_resolver.input_example = None

    @rank_zero_only
    def on_validation_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Set the mode tag for standalone validation without changing a fit run's mode.

        Args:
            trainer: Trainer invoking the hook; provides the active trainer function.
            pl_module: Model being validated; unused.
        """
        if trainer.state.fn != TrainerFn.VALIDATING or self._prevent_entry(trainer):
            return
        if self.logger and self.logger.run_id and self.client:
            run_id = str(self.logger.run_id)

            self.client.set_tag(run_id=run_id, key="Mode", value="validating")

    @rank_zero_only
    def on_validation_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when validation ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being validated.
        """

    @rank_zero_only
    def on_test_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Set the run's mode tag to testing on global rank zero.

        Args:
            trainer: Trainer whose global rank is checked.
            pl_module: Model being tested; unused.
        """
        if self._prevent_entry(trainer):
            return None
        if self.logger and self.logger.run_id and self.client:
            self.client.set_tag(self.logger.run_id, key="Mode", value="testing")

    def on_test_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when testing ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model being tested.
        """
        # originally, mlflow.autolog changes the mode to testing here, but we do it in on_test_start

    def on_predict_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when prediction begins.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
        """

    def on_predict_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Do nothing when prediction ends.

        Args:
            trainer: Trainer invoking the hook.
            pl_module: Model making predictions.
        """

    @rank_zero_only
    def on_exception(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", exception: BaseException) -> None:
        """Clear captured input state and leave run finalization to the logger.

        Args:
            trainer: Trainer invoking the callback; unused.
            pl_module: Model passed to the callback; unused.
            exception: Exception that interrupted execution; unused.
        """
        self._model_parameter_resolver.input_example = None
        if self._prevent_entry(trainer):
            return
        if self.logger and self.logger.run_id and self.client:
            status = RunStatus.to_string(RunStatus.FAILED)
            self.client.set_terminated(run_id=self.logger.run_id, status=status)
