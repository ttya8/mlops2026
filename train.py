import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]


def read_listings():
    key_id = os.getenv("KEY_ID")
    secret = os.getenv("SECRET_KEY") or os.getenv("ACCESS_KEY")
    if not key_id or not secret:
        raise ValueError("Передайте KEY_ID и SECRET_KEY (или ACCESS_KEY) через окружение.")

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with closing(response["Body"]) as body:
        return pd.read_csv(body, usecols=[*NUMERIC, *CATEGORICAL, "price"], low_memory=False)


def build_pipeline():
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_steps, NUMERIC),
        ("categorical", category_steps, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("regression", Ridge(alpha=1.0, solver="lsqr")),
    ])


def save_model(pipeline, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Заменяем предыдущую модель только после полной записи нового файла в тот же том.
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(path)



def main():
    df = read_listings()
    X = df[NUMERIC + CATEGORICAL]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"Train: {len(X_train)}, test: {len(X_test)}")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")

    model_path = Path(os.environ["MODEL_PATH"])
    save_model(pipeline, model_path)
    print(f"Модель сохранена: {model_path} ({model_path.stat().st_size} байт)")


if __name__ == "__main__":
    main()
