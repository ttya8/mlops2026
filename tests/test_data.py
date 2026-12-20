from unittest.mock import patch

import pandas as pd

from train import read_listings


def test_read_listings(sample_data, monkeypatch, tmp_path):
    X, y = sample_data
    expected = X.assign(price=y)
    path = tmp_path / "listings.csv"
    expected.assign(unused="ignore").to_csv(path, index=False)

    
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setenv("KEY_ID", "test-id")
    monkeypatch.setenv("ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    
    with path.open("rb") as file, patch("train.boto3.client") as client:
        s3 = client.return_value
        s3.get_object.return_value = {"Body": file}
        result = read_listings()
        assert file.closed

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="test.csv")
    pd.testing.assert_frame_equal(result, expected)
