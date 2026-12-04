"""Unit tests for src/config.py and the small torch layers in src/bert_layers.py."""

import pytest

from config import Config, PathConfig, RandomForestConfig, TemporalConfig

torch = pytest.importorskip("torch")
from bert_layers import FocalLoss, MaxPooling, MeanPooling, SinusoidalTimeEncoding  # noqa: E402


# --- config ---------------------------------------------------------------------

def test_velocity_multiplier_is_window_ratio():
    assert TemporalConfig().velocity_multiplier == 4.0
    assert TemporalConfig(observation_window_days=21, velocity_short_window_days=7).velocity_multiplier == 3.0


def test_path_config_derives_paths_and_creates_dirs(tmp_path):
    p = PathConfig(project_root=tmp_path)
    assert p.raw_data == tmp_path / "events.csv"
    assert p.processed_data == tmp_path / "data" / "customers.parquet"
    assert p.models_dir.is_dir() and p.processed_data.parent.is_dir()


def test_configs_are_frozen(tmp_path):
    cfg = Config(paths=PathConfig(project_root=tmp_path))
    with pytest.raises(Exception):
        cfg.temporal = TemporalConfig()


def test_random_forest_params_round_trip():
    assert RandomForestConfig().to_sklearn_params() == dict(
        n_estimators=200, max_depth=10, min_samples_split=5, random_state=42, class_weight="balanced", n_jobs=-1)


# --- SinusoidalTimeEncoding ----------------------------------------------------------

def test_time_encoding_shape():
    enc = SinusoidalTimeEncoding(encoding_dim=8)
    assert enc(torch.rand(2, 5) * 100).shape == (2, 5, 8)


def test_zero_gap_encodes_to_sin0_cos1():
    """log(0 + 1) = 0, so every sin half is 0 and every cos half is 1."""
    out = SinusoidalTimeEncoding(encoding_dim=8)(torch.zeros(1, 1))[0, 0]
    assert torch.allclose(out[:4], torch.zeros(4)) and torch.allclose(out[4:], torch.ones(4))


def test_first_frequency_band_is_log_time():
    """inv_freq[0] = 1, so the first sin channel is sin(log(dt + 1))."""
    dt = torch.tensor([[5.0, 3600.0]])
    out = SinusoidalTimeEncoding(encoding_dim=8)(dt)
    assert torch.allclose(out[0, :, 0], torch.sin(torch.log(dt[0] + 1)))


# --- FocalLoss -------------------------------------------------------------------------

def test_focal_loss_with_gamma_zero_equals_cross_entropy():
    logits = torch.randn(6, 2, generator=torch.Generator().manual_seed(0))
    targets = torch.tensor([0, 1, 1, 0, 1, 0])
    assert torch.allclose(FocalLoss(gamma=0.0)(logits, targets),
                          torch.nn.functional.cross_entropy(logits, targets))


def test_focal_loss_down_weights_easy_examples():
    """A confidently correct prediction loses more relative weight than a hard one."""
    easy = torch.tensor([[4.0, -4.0]]); hard = torch.tensor([[0.2, -0.2]]); t = torch.tensor([0])
    ce = torch.nn.functional.cross_entropy
    assert FocalLoss(2.0)(easy, t) / ce(easy, t) < FocalLoss(2.0)(hard, t) / ce(hard, t)


def test_focal_loss_alpha_weights_classes():
    """alpha applies to class 1 and (1 - alpha) to class 0."""
    logits = torch.zeros(1, 2)
    base = FocalLoss(0.0)(logits, torch.tensor([1]))
    assert torch.allclose(FocalLoss(0.0, alpha=0.25)(logits, torch.tensor([1])), 0.25 * base)
    assert torch.allclose(FocalLoss(0.0, alpha=0.25)(logits, torch.tensor([0])), 0.75 * base)


# --- pooling (mask: True = valid token) -------------------------------------------------

def test_mean_pooling_ignores_padding():
    x = torch.tensor([[[1.0], [3.0], [100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert MeanPooling()(x, mask).item() == pytest.approx(2.0)
    assert MeanPooling()(x).item() == pytest.approx(104 / 3)


def test_max_pooling_ignores_padding():
    x = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert MaxPooling()(x, torch.tensor([[True, True, False]])).item() == 3.0


def test_mean_pooling_all_padding_returns_zero_not_nan():
    out = MeanPooling()(torch.ones(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool))
    assert not torch.isnan(out).any() and torch.all(out == 0)
