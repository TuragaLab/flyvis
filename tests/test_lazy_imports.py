import subprocess
import sys
from typing import get_args, get_type_hints

import numpy as np
import torch

from flyvis.analysis import clustering
from flyvis.datasets.rendering import eye


def test_no_eager_imports():
    code = """
import sys
import flyvis
from flyvis.analysis.clustering import scale_tensor
from flyvis.datasets.rendering.eye import BoxEye, HexEye

assert "torchvision" not in sys.modules
assert "sklearn" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_runtime_type_hints():
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import MinMaxScaler

    scale = get_type_hints(clustering.scale_tensor)
    mixture = get_type_hints(clustering.gaussian_mixture)
    plot = get_type_hints(clustering.plot_embedding)
    assert get_args(scale["return"])[1] is MinMaxScaler
    assert get_args(mixture["return"])[1] is GaussianMixture
    assert GaussianMixture in get_args(plot["gm"])


def test_direct_imports():
    from sklearn import mixture, preprocessing
    from torchvision.transforms import functional

    from flyvis.analysis.clustering import GaussianMixture, MinMaxScaler
    from flyvis.datasets.rendering.eye import ttf

    assert GaussianMixture is mixture.GaussianMixture
    assert MinMaxScaler is preprocessing.MinMaxScaler
    assert ttf is functional


def test_render_without_resize(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision.transforms.functional", None)
    box = eye.BoxEye(extent=1, kernel_size=3)
    hex_eye = eye.HexEye(n_ommatidia=7, ppo=3, dtype=torch.float32)
    frames = torch.ones(2, 9, 9)
    assert box(frames[None]).shape == (1, 2, 1, 7)
    assert hex_eye(frames).shape == (2, 7)


def test_resize_small_frames():
    from torchvision.transforms.functional import resize

    frames = torch.arange(12, dtype=torch.float32).view(2, 2, 3)
    box = eye.BoxEye(extent=1, kernel_size=3)
    resized = resize(frames[None], box.min_frame_size.tolist())
    torch.testing.assert_close(box(frames[None]), box(resized))
    torch.testing.assert_close(box.hex_render(frames[None]), box.hex_render(resized))

    hex_eye = eye.HexEye(n_ommatidia=7, ppo=3, dtype=torch.float32)
    resized = resize(frames, [hex_eye.monitor_height_px, hex_eye.monitor_width_px])
    torch.testing.assert_close(hex_eye(frames), hex_eye(resized))


def test_scaling_and_gaussian_mixture():
    data = np.array([[1.0], [2.0], [9.0], [10.0]])
    scaled, scaler = clustering.scale_tensor(data)
    np.testing.assert_allclose(scaled[:, 0], [0, 1 / 9, 8 / 9, 1])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), data)

    mask = np.ones(len(data), dtype=bool)
    labels, model, scores, counts = clustering.gaussian_mixture(
        scaled, mask, range_n_clusters=[2]
    )
    np.testing.assert_array_equal(counts, [2])
    np.testing.assert_array_equal(labels, model.predict(scaled))
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert np.isfinite(scores).all()
