import pandas as pd
import pytest


@pytest.mark.parametrize("bedrooms", [1, None])
def test_api_matches_pipeline(client, valid_row, fitted_pipeline, bedrooms):
    valid_row["bedrooms"] = bedrooms
    response = client.post("/predict", json=valid_row)

    assert response.status_code == 200
    expected = fitted_pipeline.predict(pd.DataFrame([valid_row]))[0]
    assert response.json() == {"predicted_price": round(float(expected), 2)}
