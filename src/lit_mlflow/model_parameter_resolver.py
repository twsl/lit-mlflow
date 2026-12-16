from collections.abc import Callable, Mapping
from inspect import Parameter, signature
from typing import Any

from lightning.fabric.utilities.rank_zero import rank_zero_warn
import lightning.pytorch as pl
from torch import Tensor


class ModelParameterResolver:
    def __init__(
        self,
        input_example_fn: Callable[[Any], Tensor | tuple[Tensor, ...] | list[Tensor]] | None = None,
    ) -> None:
        """Initialize captured model inputs and their optional selector."""
        self.input_example_fn = input_example_fn
        self.input_example: tuple[Tensor, ...] | None = None
        self.input_example_resolution_warned = False

    def reset(self) -> None:
        """Clear captured input state for a new training run."""
        self.input_example = None
        self.input_example_resolution_warned = False

    @staticmethod
    def get_tensors(value: Any, role: str) -> tuple[Tensor, ...]:
        """Validate and normalize a tensor example into a tuple."""
        samples = (value,) if isinstance(value, Tensor) else value
        if (
            not isinstance(samples, (tuple, list))
            or not samples
            or not all(isinstance(sample, Tensor) for sample in samples)
        ):
            raise ValueError(
                f"Model {role} must be a tensor or a non-empty tuple/list of tensors; "
                "use input_example_fn to select model inputs."
            )
        return tuple(samples)

    @classmethod
    def resolve_inputs(cls, pl_module: "pl.LightningModule", batch: Any) -> tuple[Tensor, ...]:
        """Resolve positional model inputs from a tensor, mapping, or sequence batch.

        Args:
            pl_module: Model whose forward signature identifies input names and count.
            batch: Training batch or Lightning example input.

        Returns:
            Tensor inputs suitable for a positional forward call.
        """
        if isinstance(batch, Tensor):
            return (batch,)

        try:
            forward_signature = signature(pl_module.forward)
        except (TypeError, ValueError) as exc:
            raise ValueError("Could not inspect LightningModule.forward(...).") from exc

        positional_parameters = tuple(
            parameter
            for parameter in forward_signature.parameters.values()
            if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        )
        if not positional_parameters:
            raise ValueError("forward(...) has no fixed positional inputs.")

        if isinstance(batch, Mapping):
            inputs = []
            for parameter in positional_parameters:
                if parameter.name not in batch:
                    if parameter.default is Parameter.empty:
                        raise ValueError(f"batch is missing forward input '{parameter.name}'.")
                    break
                inputs.append(batch[parameter.name])
        elif isinstance(batch, (tuple, list)):
            inputs = list(batch[: len(positional_parameters)])
        else:
            raise TypeError(f"unsupported batch type '{type(batch).__name__}'.")

        try:
            forward_signature.bind(*inputs)
        except TypeError as exc:
            raise ValueError("batch does not match the forward(...) signature.") from exc
        return cls.get_tensors(tuple(inputs), "input")

    def set_input_example(self, samples: tuple[Tensor, ...]) -> None:
        """Store detached CPU copies of resolved model inputs."""
        self.input_example = tuple(sample.detach().cpu().clone() for sample in samples)

    def warn_resolution_failure(self, reason: str) -> None:
        """Warn once when automatic PT2 input resolution fails."""
        if not self.input_example_resolution_warned:
            rank_zero_warn(
                "Could not resolve model inputs automatically; model signatures may be omitted or PT2 export "
                f"may fall back to pickle. Reason: {reason}"
            )
            self.input_example_resolution_warned = True

    def capture_model_example(self, pl_module: "pl.LightningModule") -> bool:
        """Capture Lightning's standard example input when available and valid."""
        example_input = getattr(pl_module, "example_input_array", None)
        if example_input is None:
            return False

        try:
            samples = self.resolve_inputs(pl_module, example_input)
        except (TypeError, ValueError) as exc:
            self.warn_resolution_failure(str(exc))
            return False

        self.set_input_example(samples)
        return True

    def capture_batch(self, pl_module: "pl.LightningModule", batch: Any) -> bool:
        """Capture model inputs from a training batch when none are stored yet."""
        if self.input_example is not None:
            return True
        try:
            if self.input_example_fn is not None:
                samples = self.get_tensors(self.input_example_fn(batch), "input")
            else:
                samples = self.resolve_inputs(pl_module, batch)
        except Exception as exc:
            self.warn_resolution_failure(str(exc))
            return False
        self.set_input_example(samples)
        return True

    @staticmethod
    def validate_forward(pl_module: "pl.LightningModule") -> None:
        """Reject PT2 export when LightningModule has no forward implementation."""
        if type(pl_module).forward is pl.LightningModule.forward:
            raise ValueError(
                "PT2 export requires LightningModule.forward(...). "
                "Implement it as a call to the internal inference model."
            )
