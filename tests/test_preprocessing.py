"""Unit tests for src/preprocessing.py: temporal windows, features and labels.

A tiny hand-built event log is used so every expected value can be worked out
by hand. Timeline (days relative to the cutoff, which is max_date - 30 days):

    A: login -20, support_ticket -10, login -1, and an event at +30 (= max_date)
    B: login -29 (outside the 28-day window), error -3, nothing after cutoff
    E: feature_x_used exactly at the cutoff, nothing after
    F: only an event after the cutoff (never observed, so no feature row)
"""
from datetime import timedelta

import pandas as pd
import pytest

from config import Config, PathConfig
from preprocessing import ChurnFeatureEngineer

MAX = pd.Timestamp("2025-08-31T12:00:00Z")
CUT = MAX - timedelta(days=30)


def _ev(cust, day, kind, value=1.0):
    return dict(customer_id=cust, event_timestamp=(CUT + timedelta(days=day)).isoformat(),
                event_type=kind, event_value=value, label_churn_30d=0)


@pytest.fixture
def events():
    return pd.DataFrame([
        _ev("A", -20, "login"), _ev("A", -10, "support_ticket", 2.0), _ev("A", -1, "login"), _ev("A", 30, "login"),
        _ev("B", -29, "login"), _ev("B", -3, "error"),
        _ev("E", 0, "feature_x_used"),
        _ev("F", 5, "login"),
    ])


@pytest.fixture
def config(tmp_path):
    # PathConfig mkdirs data/ and artifacts/ under project_root, so point it at tmp_path.
    return Config(paths=PathConfig(project_root=tmp_path))


@pytest.fixture
def features(events, config):
    fe = ChurnFeatureEngineer(config)
    return fe.fit_transform(events).set_index("customer_id"), fe


# --- windows -----------------------------------------------------------------------

def test_cutoff_is_max_date_minus_prediction_window(features):
    _, fe = features
    assert fe.cutoff_date == CUT


def test_observation_window_is_half_open_28_days(features):
    """(cutoff - 28d, cutoff]: B's day -29 login is dropped, E's event exactly at the
    cutoff is kept, and F (seen only after the cutoff) gets no feature row."""
    df, _ = features
    assert set(df.index) == {"A", "B", "E"}
    assert df.loc["B", "f_total_events"] == 1
    assert df.loc["E", "f_total_events"] == 1


def test_no_feature_uses_post_cutoff_events(features):
    """A's event at +30 must not be counted (leakage check)."""
    df, _ = features
    assert df.loc["A", "f_total_events"] == 3
    assert df.loc["A", "f_total_event_value"] == pytest.approx(4.0)


# --- labels --------------------------------------------------------------------------

def test_churn_label_is_absence_after_cutoff(features):
    """Churned = no events after the cutoff: A stayed, B and E churned."""
    df, _ = features
    assert df.label_churn_30d.to_dict() == {"A": 0, "B": 1, "E": 1}


# --- feature values, worked by hand ---------------------------------------------------

def test_velocity_ratio_scales_last_7_days_to_28(features):
    """ratio = L7 * (28/7) / L28. A: 1 of 3 events in the last 7 days -> 4/3.
    A logins: 1 of 2 -> 2.0. B: 1 of 1 -> 4.0; B has no logins in window -> 0."""
    df, _ = features
    assert df.loc["A", "f_velocity_ratio"] == pytest.approx(4 / 3)
    assert df.loc["A", "f_login_velocity_ratio"] == pytest.approx(2.0)
    assert df.loc["B", "f_velocity_ratio"] == pytest.approx(4.0)
    assert df.loc["B", "f_login_velocity_ratio"] == 0


def test_days_since_last_event(features):
    df, _ = features
    assert df.loc["A", "f_days_since_last_event"] == pytest.approx(1.0)
    assert df.loc["B", "f_days_since_last_event"] == pytest.approx(3.0)
    assert df.loc["E", "f_days_since_last_event"] == pytest.approx(0.0)


def test_friction_index_is_smoothed_ticket_to_login_ratio(features):
    """(tickets + 1) / (logins + 1): A = 2/3; B (no tickets, no logins) = 1."""
    df, _ = features
    assert df.loc["A", "f_friction_index"] == pytest.approx(2 / 3)
    assert df.loc["B", "f_friction_index"] == pytest.approx(1.0)


def test_error_rate(features):
    df, _ = features
    assert df.loc["B", "f_error_rate"] == pytest.approx(1.0, rel=1e-5)
    assert df.loc["A", "f_error_rate"] == 0


def test_per_event_type_counts(features):
    df, _ = features
    assert df.loc["A", "f_count_login"] == 2
    assert df.loc["A", "f_count_support_ticket"] == 1
    assert df.loc["B", "f_count_error"] == 1
    assert df.loc["A", "f_unique_event_types"] == 2


def test_input_frame_is_not_mutated(events, config):
    before = events.copy()
    ChurnFeatureEngineer(config).fit_transform(events)
    pd.testing.assert_frame_equal(events, before)
