import warnings

import lightning.pytorch as pl
import pytest
import torch
from torch import Tensor

from lit_mlflow.model_parameter_resolver import ModelParameterResolver


@pytest.mark.parametrize("batch_type", ["mapping", "sequence"])
def test_resolve_inputs_selects_forward_arguments(
    batch_type: str,
    two_input_model: pl.LightningModule,
) -> None:
    features = torch.ones(2, 3)
    offsets = torch.full((2, 3), 2.0)
    targets = torch.zeros(2, 3)
    batch = (
        {"features": features, "offsets": offsets, "targets": targets}
        if batch_type == "mapping"
        else (features, offsets, targets)
    )

    inputs = ModelParameterResolver.resolve_inputs(two_input_model, batch)

    assert inputs == (features, offsets)


def test_resolve_inputs_reports_missing_required_mapping_value(two_input_model: pl.LightningModule) -> None:
    resolver = ModelParameterResolver()

    with pytest.raises(ValueError, match="batch is missing forward input 'offsets'"):
        resolver.resolve_inputs(two_input_model, {"features": torch.ones(1, 2)})


def test_capture_batch_clones_input_and_only_captures_once(two_input_model: pl.LightningModule) -> None:
    resolver = ModelParameterResolver(input_example_fn=lambda batch: batch["features"])
    source = torch.tensor([[1.0], [2.0]], requires_grad=True)

    assert resolver.capture_batch(two_input_model, {"features": source})
    source.detach().zero_()
    assert resolver.capture_batch(two_input_model, {"features": torch.full((2, 1), 9.0)})

    assert resolver.input_example is not None
    assert not resolver.input_example[0].requires_grad
    torch.testing.assert_close(resolver.input_example[0], torch.tensor([[1.0], [2.0]]))

    resolver.reset()
    assert resolver.input_example is None


def test_capture_batch_warns_only_once_for_unresolvable_input() -> None:
    resolver = ModelParameterResolver()
    model = pl.LightningModule()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not resolver.capture_batch(model, {"features": torch.ones(1, 1)})
        assert not resolver.capture_batch(model, {"features": torch.ones(1, 1)})

    assert len([warning for warning in caught if "Could not resolve model inputs" in str(warning.message)]) == 1
    assert resolver.input_example is None


def test_capture_batch_tolerates_selector_failure(two_input_model: pl.LightningModule) -> None:
    def fail_selector(batch: object) -> Tensor:
        raise RuntimeError("selector failed")

    resolver = ModelParameterResolver(input_example_fn=fail_selector)

    with pytest.warns(UserWarning, match="Could not resolve model inputs automatically"):
        assert not resolver.capture_batch(two_input_model, object())

    assert resolver.input_example is None


def test_validate_forward_rejects_lightning_base_forward(two_input_model: pl.LightningModule) -> None:
    with pytest.raises(ValueError, match="requires LightningModule.forward"):
        ModelParameterResolver.validate_forward(pl.LightningModule())

    ModelParameterResolver.validate_forward(two_input_model)
