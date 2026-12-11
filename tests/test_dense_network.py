"""Dense CNN (F7): its network, loss and matcher on synthetic data, in the GPU environment; no SD302 image is read.
The window's side is a parameter (F8), read back from a saved network; 64 keeps F7's network exactly; a probe
described at its 16 px grid points only scores as its whole grid."""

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


def _cpu_matcher(tmp_path, monkeypatch, patch=64):
    from fpl3.dense import matcher, network
    monkeypatch.setattr(network, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(matcher, "DEVICE", torch.device("cpu"))
    torch.manual_seed(0)
    path = tmp_path / f"model-{patch}.pt"
    torch.save(network.DenseDescriptor(patch).state_dict(), path)
    return matcher.DenseMatcher(path)


def _synthetic_print():
    rng = np.random.default_rng(2)
    ys, xs = np.mgrid[0:240, 0:240].astype(np.float64)
    field = 0.004 * (xs - 120) ** 2 / 10 + 0.002 * ys  # curved ridges, different across the print
    image = (128 + 90 * np.cos(2 * math.pi * (ys + 20 * np.sin(xs / 37) + field) / 18)).astype(np.uint8)
    return np.clip(image.astype(int) + rng.integers(-20, 20, image.shape), 0, 255).astype(np.uint8)


def test_the_matcher_finds_a_print_in_itself_and_its_template_round_trips(tmp_path, monkeypatch):
    from fpl3.dense import matcher
    m = _cpu_matcher(tmp_path, monkeypatch)
    described = m.describe(_synthetic_print())
    assert described["desc"].shape == (len(described["xy"]), 128) and described["coarse"].any()
    assert m.compare(described, described) >= 3
    again = matcher.template_from(matcher.template_bytes(described), torch.device("cpu"))
    assert np.array_equal(again["xy"], described["xy"]) and torch.equal(again["desc"], described["desc"])


@pytest.mark.parametrize("patch", [32, 64, 128])
def test_a_saved_networks_window_side_is_read_from_its_weights(patch, tmp_path, monkeypatch):
    from fpl3.dense import network
    assert network.window_of(network.DenseDescriptor(patch).state_dict()) == patch
    assert _cpu_matcher(tmp_path, monkeypatch, patch).patch == patch
    with pytest.raises(ValueError):
        network.window_of({})


def test_a_probe_described_at_its_16_px_points_scores_as_its_whole_grid(tmp_path, monkeypatch):
    m = _cpu_matcher(tmp_path, monkeypatch)
    image = _synthetic_print()
    whole, probe = m.describe(image), m.describe(image, probe=True)
    assert probe["coarse"].all() and np.array_equal(probe["xy"], whole["xy"][whole["coarse"]])
    coarse = torch.from_numpy(whole["coarse"])
    assert torch.allclose(probe["desc"].float(), whole["desc"][coarse].float(), atol=1e-3)
    other = m.describe(np.roll(image, (6, -9), axis=(0, 1)))  # the same print placed again
    assert m.compare(probe, other) == m.compare(whole, other)
    assert m.compare(probe, whole) == m.compare(whole, whole) >= 3


@pytest.mark.parametrize("patch,parameters", [(32, 1334560), (64, 1482016), (128, 1629472)])
def test_each_window_side_ends_in_an_8_by_8_map_and_64_is_f7s_network(patch, parameters):
    from fpl3.dense import network
    net = network.DenseDescriptor(patch).eval()
    assert sum(p.numel() for p in net.parameters()) == parameters
    out = net(network.standardise(torch.rand(3, 1, patch, patch)))
    assert out.shape == (3, 128) and torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)
    if patch == 64:  # the pinned model's layers, names and shapes
        f7 = {k: v.shape for k, v in network.DenseDescriptor().state_dict().items()}
        assert {k: v.shape for k, v in net.state_dict().items()} == f7
    image = np.full((300, 300), 200, np.uint8)
    crops, centre = network.windows([image], np.zeros(2, int), np.array([[150.0, 150.0], [5.0, 290.0]]), patch)
    assert crops.shape == (2, 2 * patch, 2 * patch)
    windows = network.sample(torch.from_numpy(crops).float() / 255, torch.from_numpy(centre), torch.zeros(2), patch=patch)
    assert windows.shape == (2, 1, patch, patch)
    g = torch.Generator().manual_seed(1)
    assert network.photometric(windows, g).shape == windows.shape
    with pytest.raises(ValueError):
        network.DenseDescriptor(48)
