import torch

from highlights.models.spotting import NetVLAD, NetVLADPlusPlus, build_model


def test_netvlad_output_shape_and_unit_norm() -> None:
    out = NetVLAD(num_clusters=4, dim=8)(torch.randn(3, 15, 8))
    assert out.shape == (3, 32)
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)


def test_netvladpp_logits_shape_and_gradients() -> None:
    model = NetVLADPlusPlus(input_dim=8, num_classes=17, vocab_size=8)
    logits = model(torch.randn(2, 30, 8))
    assert logits.shape == (2, 17)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_build_model_from_config() -> None:
    cfg = {"features": {"dim": 8}, "model": {"name": "netvladpp", "vocab_size": 8}}
    assert isinstance(build_model(cfg), NetVLADPlusPlus)
