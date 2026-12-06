import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: FiniteFloat | None = Field(ge=-90, le=90)
    longitude: FiniteFloat | None = Field(ge=-180, le=180)
    accommodates: int | None = Field(ge=0)
    bathrooms: FiniteFloat | None = Field(ge=0)
    bedrooms: int | None = Field(ge=0)
    beds: int | None = Field(ge=0)
    minimum_nights: int | None = Field(ge=0)
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "/artifacts/model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Inside Airbnb: Прогноз стоимости проживания за ночь", lifespan=lifespan)


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing, request: Request):
    row = {
        key: float("nan") if value is None else value
        for key, value in listing.model_dump().items()
    }
    prediction = request.app.state.pipeline.predict(pd.DataFrame([row]))
    return Prediction(predicted_price=round(float(prediction[0]), 2))
