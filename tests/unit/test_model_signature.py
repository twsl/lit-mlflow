import torch

from lit_mlflow import MlFlowAutoCallback
from lit_mlflow.model_signature import ModelSignature


def test_pt2_signature_round_trips_without_mlflow_signature() -> None:
    callback = MlFlowAutoCallback(serialization_format="pt2")
    input_example = (torch.ones(2, 3),)

    signature = callback._model_saver.resolve_model_signature(input_example)

    assert isinstance(signature, ModelSignature)
    assert ModelSignature.from_dict(signature.to_dict()) == signature
    assert signature.to_dict() == {
        "inputs": '[{"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 3]}}]',
        "outputs": None,
        "params": None,
    }
