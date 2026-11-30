import torch
from vision.fusion import FeatureFusion


def test_feature_fusion():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = FeatureFusion(
        image_feature_dim=512,
        telemetry_feature_dim=64,
        output_dim=256
    ).to(device)

    # Simulated encoder outputs
    image_features = torch.randn(4, 512).to(device)
    telemetry_features = torch.randn(4, 64).to(device)

    # Forward pass
    fused_features = model(
        image_features,
        telemetry_features
    )

    print("Image features:", image_features.shape)
    print("Telemetry features:", telemetry_features.shape)
    print("Fused features:", fused_features.shape)

    assert fused_features.shape == (4, 256)
    assert torch.isfinite(fused_features).all()

    # Backward pass
    loss = fused_features.mean()
    loss.backward()

    assert model.fusion_network[0].weight.grad is not None

    print("Fusion forward pass: PASSED")
    print("Fusion backward pass: PASSED")


if __name__ == "__main__":
    test_feature_fusion()
