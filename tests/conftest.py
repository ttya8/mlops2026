import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from train import build_pipeline, save_model


@pytest.fixture
def sample_data():
    
    X = pd.DataFrame({
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.19, -0.20, -0.17, -0.15, -0.16, -0.12],
        "accommodates": [2, 1, 4, 2, 3, 5],
        "bathrooms": [1, 1, 2, 1, 1.5, 2],
        "bedrooms": [1, 1, 2, None, 2, 3],
        "beds": [1, 1, 3, 1, 2, 3],
        "minimum_nights": [2, 1, 3, 1, 2, 4],
        "neighbourhood_cleansed": ["Camden", "Newham", "Camden", "Newham", "Camden", "Newham"],
        "property_type": ["Flat", "House", "Flat", "Flat", "House", "House"],
        "room_type": ["Entire home", "Private room", "Entire home", "Private room", "Entire home", "Entire home"],
    })
    y = pd.Series([130, 65, 210, 85, 170, 240], name="price")
    return X, y


@pytest.fixture
def fitted_pipeline(sample_data):
    X, y = sample_data
    return build_pipeline().fit(X, y)


@pytest.fixture
def model_path(fitted_pipeline, tmp_path):
    path = tmp_path / "artifacts" / "model.pkl"
    save_model(fitted_pipeline, path)
    return path


@pytest.fixture
def client(model_path, monkeypatch):
    
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_row(sample_data):
    X, _ = sample_data
    return X.iloc[0].to_dict()
