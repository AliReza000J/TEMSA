from pathlib import Path

import torch
import yaml

from models.factory import build_model


CONFIG_PATH = Path("configs/default.yaml")


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def test_factory_models():
    cfg = load_config()

    batch_size = 4
    window = cfg["dataset"]["window"]
    input_dim = cfg["dataset"]["input_dim"]
    num_classes = cfg["dataset"]["num_classes"]

    x = torch.randn(
        batch_size,
        window,
        input_dim,
    )

    # ---------------------------------------------------------
    # 1. CNN baseline
    # ---------------------------------------------------------

    cfg["model"]["name"] = "cnn"
    cfg["model"]["backbone"] = "cnn"

    model = build_model(cfg)

    logits = model(x)

    print("\nCNN")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)
    print(
        "parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )


    # ---------------------------------------------------------
    # 2. TEMSA-CNN
    # ---------------------------------------------------------

    cfg["model"]["name"] = "temsa"
    cfg["model"]["backbone"] = "cnn"

    model = build_model(cfg)

    logits, branches = model(
        x,
        return_branch_features=True,
    )

    print("\nTEMSA-CNN")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)

    for depth, feature in branches.items():
        print(
            f"depth={depth}:",
            feature.shape,
        )

    print(
        "parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    for depth in model.depths:
        assert branches[depth].shape == (
            batch_size,
            cfg["model"]["cnn"]["channels"],
            window,
        )


    # ---------------------------------------------------------
    # 3. LSTM baseline
    # ---------------------------------------------------------

    cfg["model"]["name"] = "lstm"
    cfg["model"]["backbone"] = "lstm"

    model = build_model(cfg)

    logits = model(x)

    print("\nLSTM")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)
    print(
        "parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )


    # ---------------------------------------------------------
    # 4. TEMSA-LSTM
    # ---------------------------------------------------------

    cfg["model"]["name"] = "temsa"
    cfg["model"]["backbone"] = "lstm"

    model = build_model(cfg)

    logits, branches = model(
        x,
        return_branch_features=True,
    )

    print("\nTEMSA-LSTM")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)

    for depth, feature in branches.items():
        print(
            f"depth={depth}:",
            feature.shape,
        )

    print(
        "parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    for depth in model.depths:
        assert branches[depth].shape == (
            batch_size,
            model.feature_dim,
            window,
        )


    # ---------------------------------------------------------
    # 5. TABL / CTABL baseline
    # ---------------------------------------------------------

    cfg["model"]["name"] = "tabl"
    cfg["model"]["backbone"] = "tabl"

    model = build_model(cfg)

    logits = model(x)

    print("\nTABL / CTABL")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)
    print(
        "parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    # Check the expected paper architecture.
    assert model.bl1.d1 == 144
    assert model.bl1.t1 == 15
    assert model.bl1.d2 == 60
    assert model.bl1.t2 == 10

    assert model.bl2.d1 == 60
    assert model.bl2.t1 == 10
    assert model.bl2.d2 == 120
    assert model.bl2.t2 == 5

    assert model.tabl.d1 == 120
    assert model.tabl.t1 == 5
    assert model.tabl.d2 == 3
    assert model.tabl.t2 == 1

    print(
        "architecture:",
        "144x15 -> 60x10 -> 120x5 -> 3x1",
    )

    # ---------------------------------------------------------
    # 6. TEMSA-TABL
    # ---------------------------------------------------------

    cfg["model"]["name"] = "temsa"
    cfg["model"]["backbone"] = "tabl"

    model = build_model(cfg)

    logits, branches = model(
        x,
        return_branch_features=True,
    )

    print("\nTEMSA-TABL")
    print("model:", type(model).__name__)
    print("logits:", logits.shape)

    for depth, feature in branches.items():
        print(
            f"depth={depth}:",
            feature.shape,
        )

    print(
        "parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # ---------------------------------------------------------
    # Output shape
    # ---------------------------------------------------------

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    # ---------------------------------------------------------
    # Branch structure
    # ---------------------------------------------------------

    assert tuple(branches.keys()) == tuple(
        model.depths
    )

    assert len(branches) == len(
        model.depths
    )

    # Each shared CTABL backbone produces:
    #
    # [B, 3, 1]
    #
    for depth in model.depths:

        assert branches[depth].shape == (
            batch_size,
            num_classes,
            1,
        )

    # ---------------------------------------------------------
    # Shared CTABL backbone architecture
    #
    # 144 x 15
    #      ↓
    # 60 x 10
    #      ↓
    # 120 x 5
    #      ↓
    # 3 x 1
    # ---------------------------------------------------------

    backbone = model.backbone

    assert backbone.bl1.d1 == 144
    assert backbone.bl1.t1 == 15
    assert backbone.bl1.d2 == 60
    assert backbone.bl1.t2 == 10

    assert backbone.bl2.d1 == 60
    assert backbone.bl2.t1 == 10
    assert backbone.bl2.d2 == 120
    assert backbone.bl2.t2 == 5

    assert backbone.tabl.d1 == 120
    assert backbone.tabl.t1 == 5
    assert backbone.tabl.d2 == 3
    assert backbone.tabl.t2 == 1

    print(
        "architecture:",
        "144x15 -> 60x10 -> 120x5 -> 3x1",
    )

    # ---------------------------------------------------------
    # Check temporal weights
    #
    # W_a:
    #   shape = [15, 144]
    #   learnable = True
    # ---------------------------------------------------------

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        assert weight.requires_grad

        assert weight.shape == (
            window,
            input_dim,
        )

    print(
        "learnable temporal weights: PASSED"
    )

    # ---------------------------------------------------------
    # Check temporal masks
    #
    # Masks must be from the END of the sequence:
    #
    # depth=3:
    #   000000000000111
    #
    # depth=5:
    #   000000000011111
    #
    # depth=10:
    #   000001111111111
    #
    # depth=15:
    #   111111111111111
    # ---------------------------------------------------------

    for depth in model.depths:

        mask = model.mask_generator.get_mask(
            depth
        )

        assert mask.shape == (
            window,
            input_dim,
        )

        # Before active region -> zero
        if depth < window:
            assert torch.all(
                mask[: window - depth] == 0
            )

        # Last `depth` positions -> one
        assert torch.all(
            mask[window - depth:] == 1
        )

    print(
        "temporal masks: PASSED"
    )

    # ---------------------------------------------------------
    # Check initialization of temporal weights
    #
    # w_a = a / sum_j(a_j)
    # ---------------------------------------------------------

    total_depth = float(
        sum(model.depths)
    )

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        expected = (
            float(depth)
            / total_depth
        )

        assert torch.allclose(
            weight.detach(),
            torch.full_like(
                weight.detach(),
                expected,
            ),
        )

    print(
        "temporal-weight initialization: PASSED"
    )

    # ---------------------------------------------------------
    # Gradient test
    #
    # Make sure W_a actually participates in
    # the computation graph.
    # ---------------------------------------------------------

    model.zero_grad()

    logits = model(x)

    loss = logits.mean()

    loss.backward()

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        assert weight.grad is not None

        print(
            f"depth={depth}: "
            f"temporal_weight_grad_norm="
            f"{weight.grad.norm().item():.6e}"
        )

    print(
        "temporal-weight gradients: PASSED"
    )

    # ---------------------------------------------------------
    # 7. BoF baseline
    # ---------------------------------------------------------

    cfg["model"]["name"] = "bof"
    cfg["model"]["backbone"] = "bof"

    model = build_model(cfg)

    logits = model(x)

    print("\nBoF")
    print(
        "model:",
        type(model).__name__,
    )

    print(
        "logits:",
        logits.shape,
    )

    print(
        "parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    print(
        "configuration:",
        f"window={model.window}, "
        f"split_horizon={model.split_horizon}, "
        f"n_codewords={model.n_codewords}, "
        f"n_conv={model.n_conv}",
    )

    # ---------------------------------------------------------
    # Output shape
    # ---------------------------------------------------------

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    # ---------------------------------------------------------
    # Reference configuration
    # ---------------------------------------------------------

    assert model.input_dim == 144
    assert model.window == 15
    assert model.num_classes == 3

    assert model.split_horizon == 5
    assert model.n_codewords == 256
    assert model.n_conv == 256

    assert model.n_levels == 3

    # ---------------------------------------------------------
    # Input convolution
    # ---------------------------------------------------------

    assert model.input_conv.in_channels == 144
    assert model.input_conv.out_channels == 256
    assert model.input_conv.kernel_size == (5,)
    assert model.input_conv.padding == (2,)

    # ---------------------------------------------------------
    # Main BoF dictionary
    # ---------------------------------------------------------

    assert model.bof_conv.in_channels == 256
    assert model.bof_conv.out_channels == 256
    assert model.bof_conv.kernel_size == (1,)

    # ---------------------------------------------------------
    # Input-level BoF dictionary
    #
    # This exists in the reference implementation even though
    # histogram2 is multiplied by zero before concatenation.
    # ---------------------------------------------------------

    assert model.bof_conv2.in_channels == 144
    assert model.bof_conv2.out_channels == 256
    assert model.bof_conv2.kernel_size == (1,)

    # ---------------------------------------------------------
    # Reference BatchNorm
    #
    # Defined in the repository, but not used in forward().
    # ---------------------------------------------------------

    assert model.bn_cnv.num_features == 256

    # ---------------------------------------------------------
    # Adaptive scaling parameters
    # ---------------------------------------------------------

    assert model.a.shape == (1,)
    assert model.c.shape == (1,)

    assert model.a2.shape == (1,)
    assert model.c2.shape == (1,)

    # ---------------------------------------------------------
    # Histogram scaling parameters
    # ---------------------------------------------------------

    assert model.n1.shape == (1,)
    assert model.n2.shape == (1,)

    assert model.n12.shape == (1,)
    assert model.n22.shape == (1,)

    assert torch.allclose(
        model.n1.detach(),
        torch.tensor([256.0]),
    )

    assert torch.allclose(
        model.n2.detach(),
        torch.tensor([5.0]),
    )

    assert torch.allclose(
        model.n12.detach(),
        torch.tensor([256.0]),
    )

    assert torch.allclose(
        model.n22.detach(),
        torch.tensor([5.0]),
    )

    # ---------------------------------------------------------
    # Classifier dimensions
    #
    # Temporal histogram:
    #     256 * 3 = 768
    #
    # Input histogram:
    #     256
    #
    # Total:
    #     1024
    # ---------------------------------------------------------

    assert model.fc1.in_features == (
        model.n_codewords
        * model.n_levels
        + model.n_codewords
    )

    assert model.fc1.in_features == 1024
    assert model.fc1.out_features == 512

    assert model.fc2.in_features == 512
    assert model.fc2.out_features == 3

    # ---------------------------------------------------------
    # Histogram shape tests
    # ---------------------------------------------------------

    x_cf = x.transpose(
        1,
        2,
    )

    histogram2 = (
        model.apply_temporal_bof_input(
            x_cf
        )
    )

    temporal_histogram = (
        model.input_conv(x_cf)
    )

    temporal_histogram = torch.tanh(
        temporal_histogram
    )

    temporal_histogram = (
        model.apply_temporal_bof(
            temporal_histogram
        )
    )

    assert histogram2.shape == (
        batch_size,
        model.n_codewords,
    )

    assert temporal_histogram.shape == (
        batch_size,
        model.n_codewords
        * model.n_levels,
    )

    # ---------------------------------------------------------
    # Final concatenated histogram
    # ---------------------------------------------------------

    histogram2_zero = (
        histogram2 * 0
    )

    combined_histogram = torch.cat(
        [
            temporal_histogram,
            histogram2_zero,
        ],
        dim=1,
    )

    assert combined_histogram.shape == (
        batch_size,
        1024,
    )

    print(
        "BoF architecture: PASSED"
    )

    print(
        "BoF histogram dimensions: PASSED"
    )

    # ---------------------------------------------------------
    # Gradient test
    # ---------------------------------------------------------

    model.zero_grad()

    logits = model(x)

    loss = logits.mean()

    loss.backward()

    assert model.input_conv.weight.grad is not None
    assert model.bof_conv.weight.grad is not None

    assert model.fc1.weight.grad is not None
    assert model.fc2.weight.grad is not None

    # The reference input-level branch is multiplied by zero.
    # Therefore its output path should not contribute a gradient.
    #
    # The parameters still exist and remain part of the model,
    # exactly as in the reference implementation.
    assert model.bof_conv2.weight.grad is not None

    print(
        "BoF gradients: PASSED"
    )

    # ---------------------------------------------------------
    # TEMSA-BoF
    # ---------------------------------------------------------

    cfg["model"]["name"] = "temsa"
    cfg["model"]["backbone"] = "bof"

    model = build_model(cfg)

    logits, branches = model(
        x,
        return_branch_features=True,
    )

    print("\nTEMSA-BoF")
    print(
        "model:",
        type(model).__name__,
    )

    print(
        "logits:",
        logits.shape,
    )

    for depth, feature in branches.items():
        print(
            f"depth={depth}:",
            feature.shape,
        )

    print(
        "parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # ---------------------------------------------------------
    # Output shape
    # ---------------------------------------------------------

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    # ---------------------------------------------------------
    # Branch structure
    # ---------------------------------------------------------

    assert tuple(branches.keys()) == tuple(
        model.depths
    )

    assert len(branches) == len(
        model.depths
    )

    # Every BoF branch produces:
    #
    # [B, 3]
    #

    for depth in model.depths:

        assert branches[depth].shape == (
            batch_size,
            num_classes,
        )

    print(
        "branch output shapes: PASSED"
    )

    # ---------------------------------------------------------
    # Shared BoF backbone
    # ---------------------------------------------------------

    backbone = model.backbone

    assert backbone.input_dim == 144
    assert backbone.window == 15

    assert backbone.split_horizon == 5
    assert backbone.n_codewords == 256
    assert backbone.n_conv == 256

    # Input convolution:
    #
    # 144 -> 256
    #

    assert backbone.input_conv.in_channels == 144
    assert backbone.input_conv.out_channels == 256
    assert backbone.input_conv.kernel_size == (5,)
    assert backbone.input_conv.padding == (2,)

    # BoF dictionary:
    #
    # 256 -> 256
    #

    assert backbone.bof_conv.in_channels == 256
    assert backbone.bof_conv.out_channels == 256
    assert backbone.bof_conv.kernel_size == (1,)

    # Input-level BoF dictionary:
    #
    # 144 -> 256
    #

    assert backbone.bof_conv2.in_channels == 144
    assert backbone.bof_conv2.out_channels == 256
    assert backbone.bof_conv2.kernel_size == (1,)

    # ---------------------------------------------------------
    # Reference classifier
    #
    # histogram:
    #
    # 256 * 3 + 256 = 1024
    #
    # 1024 -> 512 -> 3
    # ---------------------------------------------------------

    assert backbone.fc1.in_features == (
        256 * 3 + 256
    )

    assert backbone.fc1.out_features == 512

    assert backbone.fc2.in_features == 512
    assert backbone.fc2.out_features == 3

    print(
        "BoF architecture: PASSED"
    )

    # ---------------------------------------------------------
    # Temporal masks
    #
    # Masks must start from the END of the sequence.
    # ---------------------------------------------------------

    for depth in model.depths:

        mask = model.get_temporal_mask(
            depth
        )

        assert mask.shape == (
            window,
            input_dim,
        )

        # Before active region -> zero
        if depth < window:

            assert torch.all(
                mask[: window - depth] == 0
            )

        # Last `depth` positions -> one
        assert torch.all(
            mask[window - depth:] == 1
        )

    print(
        "temporal masks: PASSED"
    )

    # ---------------------------------------------------------
    # Temporal weight initialization
    #
    # w_d = d / sum_j d_j
    # ---------------------------------------------------------

    total_depth = float(
        sum(model.depths)
    )

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        expected = (
            float(depth)
            / total_depth
        )

        assert torch.allclose(
            weight.detach(),
            torch.tensor(
                expected,
                dtype=weight.dtype,
            ),
        )

    print(
        "temporal-weight initialization: PASSED"
    )

    # ---------------------------------------------------------
    # Temporal weights are learnable
    # ---------------------------------------------------------

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        assert weight.requires_grad

    print(
        "learnable temporal weights: PASSED"
    )

    # ---------------------------------------------------------
    # Gradient test
    #
    # Make sure temporal weights participate in
    # the computation graph.
    # ---------------------------------------------------------

    model.zero_grad()

    logits = model(x)

    loss = logits.mean()

    loss.backward()

    for depth in model.depths:

        weight = model.get_temporal_weight(
            depth
        )

        assert weight.grad is not None

        print(
            f"depth={depth}: "
            f"temporal_weight_grad_norm="
            f"{weight.grad.norm().item():.6e}"
        )

    print(
        "temporal-weight gradients: PASSED"
    )

if __name__ == "__main__":
    test_factory_models()
    print("\nFactory test: PASSED")