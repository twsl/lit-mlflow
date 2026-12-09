from dataclasses import is_dataclass
from typing import Any

from mlflow.types import ParamSchema, Schema
from mlflow.types.schema import convert_dataclass_to_schema


class ModelSignature:
    def __init__(
        self,
        inputs: Schema | Any = None,
        outputs: Schema | Any = None,
        params: ParamSchema | None = None,
    ) -> None:
        if inputs is not None and not isinstance(inputs, Schema) and not is_dataclass(inputs):
            raise TypeError(f"inputs must be a Schema or dataclass, got '{type(inputs).__name__}'")
        if outputs is not None and not isinstance(outputs, Schema) and not is_dataclass(outputs):
            raise TypeError(f"outputs must be a Schema or dataclass, got '{type(outputs).__name__}'")
        if params is not None and not isinstance(params, ParamSchema):
            raise TypeError(f"params must be a ParamSchema, got '{type(params).__name__}'")
        if inputs is None and outputs is None and params is None:
            raise ValueError("At least one of inputs, outputs or params must be provided")

        self.inputs = convert_dataclass_to_schema(inputs) if is_dataclass(inputs) else inputs
        self.outputs = convert_dataclass_to_schema(outputs) if is_dataclass(outputs) else outputs
        self.params = params
        self._is_signature_from_type_hint = False
        self._is_type_hint_from_example = False

    def to_dict(self) -> dict[str, str | None]:
        return {
            "inputs": self.inputs.to_json() if self.inputs is not None else None,
            "outputs": self.outputs.to_json() if self.outputs is not None else None,
            "params": self.params.to_json() if self.params is not None else None,
        }

    @classmethod
    def from_dict(cls, signature_dict: dict[str, str | None]) -> "ModelSignature":
        inputs = Schema.from_json(value) if (value := signature_dict.get("inputs")) else None
        outputs = Schema.from_json(value) if (value := signature_dict.get("outputs")) else None
        params = ParamSchema.from_json(value) if (value := signature_dict.get("params")) else None
        return cls(inputs, outputs, params)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ModelSignature)
            and self.inputs == other.inputs
            and self.outputs == other.outputs
            and self.params == other.params
        )

    def __repr__(self) -> str:
        return f"inputs: \n  {self.inputs!r}\noutputs: \n  {self.outputs!r}\nparams: \n  {self.params!r}\n"
