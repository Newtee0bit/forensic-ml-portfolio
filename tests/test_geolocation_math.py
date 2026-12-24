"""Unit tests for spherical geolocation utilities and GeoMLP architecture."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from geolocation.demo_gradio import GeoMLP, haversine_km, predict_point


def test_haversine_zero_and_quarter_earth():
    assert np.isclose(haversine_km(13.7563, 100.5018, 13.7563, 100.5018), 0.0, atol=1e-6)
    quarter = haversine_km(0.0, 0.0, 0.0, 90.0)
    assert np.isclose(quarter, 0.5 * np.pi * 6371.0, rtol=1e-4)


def test_predict_point_excludes_distant_cells():
    cell_lat = np.array([13.75, 13.80, 51.50])
    cell_lon = np.array([100.50, 100.55, -0.12])
    lat_r, lon_r = np.radians(cell_lat), np.radians(cell_lon)
    centroids = np.stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
        axis=1,
    )
    probs = np.array([0.60, 0.25, 0.15])

    lat, lon, top_cell, _ = predict_point(probs, centroids, cell_lat, cell_lon, k=3, radius_km=500.0)
    assert top_cell == 0
    assert 13.75 <= lat <= 13.80
    assert 100.50 <= lon <= 100.55


def test_geomlp_output_shape():
    model = GeoMLP(in_dim=512, hidden=1024, n_classes=1000)
    model.eval()
    logits = model(torch.randn(2, 512))
    assert logits.shape == (2, 1000)