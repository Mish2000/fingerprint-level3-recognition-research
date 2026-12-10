"""Dense CNN (F7): its network, loss and matcher on synthetic data, in the GPU environment; no SD302 image is read."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_the_network_describes_windows_with_unit_vectors():
    from fpl3.dense import network
    net = network.DenseDescriptor().eval()
    out = net(network.standardise(torch.rand(5, 1, 64, 64)))
    assert out.shape == (5, 128) and torch.allclose(out.norm(dim=1), torch.ones(5), atol=1e-5)
    g = torch.Generator().manual_seed(0)
    patches = torch.rand(4, 1, 64, 64)
    assert network.photometric(patches, g).shape == patches.shape
    angle, scale, shift = network.geometric(torch.zeros(4), g, 4.0)
    assert scale.shape == (4, 2) and shift.abs().max() <= 4.0


def test_hardnet_loss_is_zero_when_partners_are_far_closer():
    from fpl3.dense import network
    a = torch.nn.functional.normalize(torch.eye(8)[:, :8].float(), dim=1)
    assert float(network.hardnet_loss(a, a.clone(), margin=1.0)) == pytest.approx(0.0, abs=1e-6)


def test_the_matcher_finds_a_print_in_itself_and_its_template_round_trips(tmp_path, monkeypatch):
    from fpl3.dense import matcher, network
    monkeypatch.setattr(network, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(matcher, "DEVICE", torch.device("cpu"))
    torch.manual_seed(0)
    path = tmp_path / "model.pt"
    torch.save(network.DenseDescriptor().state_dict(), path)
    m = matcher.DenseMatcher(path)
    rng = np.random.default_rng(2)
    ys, xs = np.mgrid[0:240, 0:240].astype(np.float64)
    field = 0.004 * (xs - 120) ** 2 / 10 + 0.002 * ys  # curved ridges, different across the print
    image = (128 + 90 * np.cos(2 * math.pi * (ys + 20 * np.sin(xs / 37) + field) / 18)).astype(np.uint8)
    image = np.clip(image.astype(int) + rng.integers(-20, 20, image.shape), 0, 255).astype(np.uint8)
    described = m.describe(image)
    assert described["desc"].shape == (len(described["xy"]), 128) and described["coarse"].any()
    assert m.compare(described, described) >= 3
    again = matcher.template_from(matcher.template_bytes(described), torch.device("cpu"))
    assert np.array_equal(again["xy"], described["xy"]) and torch.equal(again["desc"], described["desc"])
