import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from utils.plot_module import (
    heat_map,
    probe_time,
    plot_space_variations
)


@pytest.fixture
def sample_data():
    x = np.linspace(0.0, 1.0, 11)
    t = np.linspace(0.0, 2.0, 21)

    # u has shape (time, space)
    u = np.sin(np.pi * x)[None, :] * np.exp(-t[:, None])

    return x, t, u


@pytest.fixture
def mock_show(monkeypatch):
    calls = []

    monkeypatch.setattr(plt, "show", lambda: calls.append(True))

    return calls


# ============================================================
# 1. Heat map
# ============================================================

def test_heat_map_returns_figure(sample_data, mock_show):
    x, t, u = sample_data

    fig = heat_map(x, t, u)

    assert isinstance(fig, plt.Figure)


def test_heat_map_calls_show(sample_data, mock_show):
    x, t, u = sample_data

    heat_map(x, t, u)

    assert len(mock_show) == 1


def test_heat_map_labels(sample_data, mock_show):
    x, t, u = sample_data

    fig = heat_map(x, t, u, title="Test heatmap")

    ax = fig.axes[0]

    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "t"
    assert ax.get_title() == "Test heatmap"


def test_heat_map_data(sample_data, mock_show):
    x, t, u = sample_data

    fig = heat_map(x, t, u)

    mesh = fig.axes[0].collections[0]

    # ravel: the array is 1D or 2D depending on the Matplotlib version
    np.testing.assert_allclose(np.ravel(mesh.get_array()), u.ravel())


# ============================================================
# 2. Temporal evolution at a spatial DOF
# ============================================================

def test_probe_time_returns_figure(sample_data, mock_show):
    x, t, u = sample_data

    fig = probe_time(5, t, u)

    assert isinstance(fig, plt.Figure)


def test_probe_time_calls_show(sample_data, mock_show):
    x, t, u = sample_data

    probe_time(5, t, u)

    assert len(mock_show) == 1


def test_probe_time_data(sample_data, mock_show):
    x, t, u = sample_data

    x_i = 5

    fig = probe_time(x_i, t, u)

    line = fig.axes[0].lines[0]

    np.testing.assert_allclose(line.get_xdata(), t)
    np.testing.assert_allclose(line.get_ydata(), u[:, x_i])


def test_probe_time_labels(sample_data, mock_show):
    x, t, u = sample_data

    x_i = 5

    fig = probe_time(x_i, t, u)

    ax = fig.axes[0]

    assert ax.get_xlabel() == "t"
    assert ax.get_ylabel() == f"u(t) at x_{x_i}"
    assert ax.get_title() == f"Time evolution of u at spatial DOF {x_i}"


# ============================================================
# 3. Spatial profile at a given time step
# ============================================================

def test_plot_space_variations_returns_figure(sample_data, mock_show):
    x, t, u = sample_data

    fig = plot_space_variations(5, x, u)

    assert isinstance(fig, plt.Figure)


def test_plot_space_variations_calls_show(sample_data, mock_show):
    x, t, u = sample_data

    plot_space_variations(5, x, u)

    assert len(mock_show) == 1


def test_plot_space_variations_data(sample_data, mock_show):
    x, t, u = sample_data

    t_i = 5

    fig = plot_space_variations(t_i, x, u)

    line = fig.axes[0].lines[0]

    np.testing.assert_allclose(line.get_xdata(), x)
    np.testing.assert_allclose(line.get_ydata(), u[t_i, :])


def test_plot_space_variations_labels(sample_data, mock_show):
    x, t, u = sample_data

    t_i = 5

    fig = plot_space_variations(t_i, x, u)

    ax = fig.axes[0]

    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == f"u(x) at step {t_i}"
    assert ax.get_title() == f"Spatial profile of u at time step {t_i}"