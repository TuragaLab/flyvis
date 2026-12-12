import numpy as np
import pandas as pd
import pytest
import torch
from datamate import Namespace

from flyvis.network.initialization import (
    InitialDistribution,
    Parameter,
    _group_parameters,
    get_scatter_indices,
)
from flyvis.utils.class_utils import forward_subclass

# -- Fixtures ------------------------------------------------------------------

groupby = {
    "RestingPotential": ["type"],
    "TimeConstant": ["type"],
    "SynapseSign": ["source_type", "target_type"],
    "SynapseCount": ["source_type", "target_type", "du", "dv"],
    "SynapseCountScaling": ["source_type", "target_type"],
}


@pytest.fixture(
    scope="module",
    params=[
        *[sc.__name__ for sc in InitialDistribution.__subclasses__()],
    ],
)
def initial_dist_type(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[
        *[sc.__name__ for sc in Parameter.__subclasses__()],
    ],
)
def parameter_type(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=["mean", "sample"],
)
def mode(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[True, False],
)
def grad(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[(1, 1, 1), (1, (1, 1), (1, 1)), ((1, 1), 1, 1)],
)
def value_mean_param(request):
    return request.param


@pytest.fixture(scope="module")
def initial_dist_config(initial_dist_type, grad, mode, value_mean_param):
    value, mean, std = value_mean_param
    return Namespace(
        initial_dist=initial_dist_type,
        value=value,
        mean=mean,
        std=std,
        requires_grad=grad,
        mode=mode,
    )


@pytest.fixture(scope="module")
def param_config(parameter_type, initial_dist_config):
    config = initial_dist_config
    config.update(type=parameter_type, groupby=groupby[parameter_type])
    return config


# -- InitialDistribution ------------------------------------------------------


def test_initial_distributions(initial_dist_config):
    def isclose(x, y, atol=1e-8, rtol=1e-5):
        return torch.allclose(x, torch.tensor(y, dtype=x.dtype), atol=atol, rtol=rtol)

    initial_dist = forward_subclass(
        InitialDistribution, initial_dist_config, subclass_key="initial_dist"
    )

    assert hasattr(initial_dist, "raw_values")

    assert initial_dist.raw_values.requires_grad == initial_dist_config.requires_grad

    if initial_dist_config.initial_dist == "Value":
        assert isclose(initial_dist.raw_values, initial_dist_config.value)
        assert initial_dist.raw_values.nelement() == np.count_nonzero(
            initial_dist_config.value
        )

    if initial_dist_config.initial_dist in ["Normal", "Lognormal"]:
        if initial_dist_config.mode == "mean":
            assert isclose(initial_dist.raw_values, initial_dist_config.mean)
        elif initial_dist_config.mode == "sample":
            assert not isclose(initial_dist.raw_values, initial_dist_config.mean, 0, 0)
        assert initial_dist.raw_values.nelement() == np.count_nonzero(
            initial_dist_config.mean
        )

    if initial_dist_config.initial_dist == "Lognormal":
        assert torch.equal(
            initial_dist.semantic_values, torch.exp(initial_dist.raw_values)
        )


# -- Parameter -----------------------------------------------------------------


def test_parameter(param_config, connectome):
    if param_config.type == "SynapseCount" and param_config.mode == "sample":
        pytest.skip("SynapseCount does currently not support sampling")

    param = forward_subclass(
        Parameter,
        config={
            "type": param_config.type,
            "param_config": param_config,
            "connectome": connectome,
        },
    )

    assert hasattr(param, "parameter") and isinstance(
        param.parameter, InitialDistribution
    )
    assert hasattr(param, "indices") and isinstance(param.indices, torch.Tensor)
    assert hasattr(param, "symmetry_masks") and isinstance(param.symmetry_masks, list)
    assert hasattr(param, "keys") and isinstance(param.keys, list)
    assert param.parameter.raw_values.requires_grad == param_config.requires_grad
    assert param[param.keys[0]]


@pytest.mark.parametrize("dtype", ["S1", "S2", "S4", "S8", "S12", "U4", ">U4"])
def test_group_node_parameters(dtype):
    labels = np.array(["Z", "A", "Z", "B", "A"], dtype=dtype)
    grouped, indices = _group_parameters({"type": labels}, ["type"])
    assert grouped["type"].tolist() == ["Z", "A", "B"]
    torch.testing.assert_close(indices, torch.tensor([0, 1, 0, 2, 1]))


@pytest.mark.parametrize("dtype", ["S4", "S8", "S12", "U12"])
@pytest.mark.parametrize("reduction", ["first", "mean"])
def test_group_edge_parameters(dtype, reduction):
    # Differ only in the last byte, including beyond byte eight for wide labels.
    prefix = "X" * (int(dtype[1:]) - 1)
    a, b = prefix + "a", prefix + "b"
    data = {
        "source_type": np.array([b, a, b, b, a, b], dtype=dtype),
        "target_type": np.array(["T", "T", "T", "T", "T", "U"], dtype="S2"),
        "du": np.array([1, 1, 1, -1, 1, 1], dtype=np.int32),
        "value": np.array([2, 4, 8, 9, 6, 7], dtype=np.float32),
    }
    keys = ["source_type", "target_type", "du"]
    grouped, indices = _group_parameters(data, keys, "value", reduction)
    frame = pd.DataFrame({
        key: values.astype(str) if values.dtype.kind == "S" else values
        for key, values in data.items()
    })
    groups = frame.groupby(keys, as_index=False, sort=False)
    expected = groups.first() if reduction == "first" else groups.mean()
    pd.testing.assert_frame_equal(grouped, expected)
    torch.testing.assert_close(indices, torch.tensor([0, 1, 0, 2, 1, 3]))
    torch.testing.assert_close(indices, get_scatter_indices(frame, expected, keys))


@pytest.mark.parametrize("missing", [None, np.nan])
def test_group_parameters_missing_key(missing):
    data = {"type": np.array(["Z", missing, "A"], dtype=object)}
    with pytest.raises(KeyError):
        _group_parameters(data, ["type"])
    with pytest.raises(KeyError):
        _group_parameters(data, ["unknown"])


def test_group_parameters_masked_key():
    labels = np.ma.array([b"A", b"B", b"A"], mask=[False, True, False])
    with pytest.raises(KeyError):
        _group_parameters({"type": labels}, ["type"])


def test_group_parameters_mixed_python_labels():
    grouped, indices = _group_parameters({"type": [1, "1", 1]}, ["type"])
    assert grouped["type"].tolist() == [1, "1"]
    torch.testing.assert_close(indices, torch.tensor([0, 1, 0]))


def test_get_scatter_indices_uses_supplied_group_order():
    frame = pd.DataFrame({"type": ["Z", "A", "Z"], "du": [0, -1, 0]})
    grouped = frame.iloc[[1, 0]]
    keys = ["type", "du"]
    indices = get_scatter_indices(
        dataframe=frame, grouped_dataframe=grouped, groupby=keys
    )
    torch.testing.assert_close(indices, torch.tensor([1, 0, 1]))
    with pytest.raises(KeyError):
        get_scatter_indices(frame, grouped.iloc[:1], keys)
