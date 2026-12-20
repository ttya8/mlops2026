import pickle

import numpy as np


def test_preprocessing_handles_missing_values(sample_data, fitted_pipeline):
    X, _ = sample_data
    sample = X.iloc[:3].copy()
    sample.loc[0, "bedrooms"] = np.nan
    sample.loc[1, "neighbourhood_cleansed"] = "Westminster"
    sample.loc[2, "room_type"] = np.nan

    
    preprocess = fitted_pipeline[:-1]
    transformed = preprocess.transform(sample)
    assert transformed.shape[0] == len(sample)
    assert np.isfinite(transformed).all()

    
    sample.loc[0, "bedrooms"] = X["bedrooms"].median()
    np.testing.assert_allclose(transformed, preprocess.transform(sample))


def test_predict_returns_one_price_per_row(sample_data, fitted_pipeline):
    X, _ = sample_data
    sample = X.iloc[:4]
    predictions = fitted_pipeline.predict(sample)

    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


def test_pickle_preserves_predictions(sample_data, fitted_pipeline, model_path):
    X, _ = sample_data
    with model_path.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_array_equal(restored.predict(X), fitted_pipeline.predict(X))
