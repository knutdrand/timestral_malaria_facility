"""chapkit service for Timestral-5M fine-tuned on simulated data: weekly malaria cases at health facilities."""

import asyncio
import os
import re
from datetime import date, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
from chapkit import BaseConfig
from chapkit.api import AssessedStatus, MLServiceBuilder, MLServiceInfo, ModelMetadata, PeriodType
from chapkit.artifact import ArtifactHierarchy
from chapkit.data import DataFrame
from chapkit.ml import FunctionalModelRunner
from geojson_pydantic import FeatureCollection

import forecast as F

log = structlog.get_logger()

MODEL_ID = "timestral-5M-malaria-facility (fine-tuned from mistralai/Timestral-5M)"
OUTPUT_LEVELS = np.linspace(0.01, 0.99, 100)  # written as sample_0..sample_99
PARENT = "parent"  # optional column of the data, or property of the geojson features
_WEEK = re.compile(r"^(\d{4})-?W(\d{1,2})$")


class TimestralMalariaFacilityConfig(BaseConfig):
    """Configuration for timestral_malaria_facility."""

    # Fallback horizon; chapkit overrides it per request.
    prediction_periods: int = 12


@cache
def load_model():
    return F.load()


def week_start(period: str) -> date:
    """The Monday of an ISO week ``2024-W07`` (or ``2024W07``); any other period is read as its first day."""
    match = _WEEK.match(str(period))
    if match:
        return date.fromisocalendar(int(match[1]), int(match[2]), 1)
    return pd.Timestamp(str(period).split("/")[0]).date()


def parents(locations: list[str], past: pd.DataFrame, geo: FeatureCollection | None) -> np.ndarray:
    """Each location's group as an index. The group is its ``parent``, from the data's column or from the
    geojson features' properties; locations without one, or all of them when there is none, form one group."""
    named: dict[str, str] = {}
    if geo is not None:
        for feature in geo.features:
            properties = feature.properties or {}
            if feature.id is not None and properties.get(PARENT) is not None:
                named[str(feature.id)] = str(properties[PARENT])
    if PARENT in past.columns:
        column = past.dropna(subset=[PARENT]).groupby("location")[PARENT].last()
        named.update({str(k): str(v) for k, v in column.items()})
    groups = [named.get(str(location), "") for location in locations]
    index = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    return np.array([index[g] for g in groups])


def weekly_cases(past: pd.DataFrame) -> tuple[list[str], list[date], np.ndarray]:
    """Locations, the week starts from the first to the last week of the data, and cases ``(locations, weeks)``
    with zero where there is no count, as the model was trained."""
    past = past.assign(week=[week_start(p) for p in past["time_period"]])
    table = past.pivot_table(index="location", columns="week", values="disease_cases", aggfunc="sum", dropna=False)
    first, last = min(table.columns), max(table.columns)
    weeks = [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]
    table = table.reindex(columns=weeks)
    return list(table.index), weeks, np.nan_to_num(table.to_numpy(dtype=float)).astype(np.float32)


def predict_frame(net, past: pd.DataFrame, future: pd.DataFrame, geo: FeatureCollection | None = None) -> pd.DataFrame:
    locations, weeks, cases = weekly_cases(past)
    future_periods = sorted(future["time_period"].unique(), key=week_start)  # taken as the weeks after the history
    horizon = len(future_periods)
    assert horizon <= F.MAX_HORIZON, f"at most {F.MAX_HORIZON} weeks ahead, got {horizon}"
    quantiles = F.quantiles(net, cases, parents(locations, past, geo), weeks, horizon)[: len(locations)]
    knots = F.levels(net)
    rows = [[location, period, *np.interp(OUTPUT_LEVELS, knots, quantiles[i, h])]
            for i, location in enumerate(locations) for h, period in enumerate(future_periods)]
    return pd.DataFrame(rows, columns=["location", "time_period"] + [f"sample_{i}" for i in range(len(OUTPUT_LEVELS))])


async def on_train(config: TimestralMalariaFacilityConfig, data: DataFrame, geo: FeatureCollection | None = None) -> Any:
    """Nothing is fitted to the data: the weights were fine-tuned beforehand on simulated data. Load them once
    and return only the model id, since chapkit pickles whatever is returned into its database."""
    await asyncio.to_thread(load_model)  # off the event loop, so polls still get answered
    log.info("model_ready", model_id=MODEL_ID)
    return MODEL_ID


async def on_predict(config: TimestralMalariaFacilityConfig, model: Any, historic: DataFrame, future: DataFrame,
                     geo: FeatureCollection | None = None) -> DataFrame:
    """Forecast every location for the future weeks, from the weekly case counts alone."""
    net = await asyncio.to_thread(load_model)
    # Slow, CPU-bound torch call: run it in a thread so the server keeps answering polls and /health.
    out = await asyncio.to_thread(predict_frame, net, historic.to_pandas(), future.to_pandas(), geo)
    log.info("predictions_made", rows=len(out))
    return DataFrame.from_pandas(out)


info = MLServiceInfo(
    id="timestral-malaria-facility",
    display_name="Timestral malaria, weekly facilities (5M, fine-tuned on simulations)",
    version="0.1.0",
    description=(
        "Mistral AI's Timestral-5M time-series foundation model, fine-tuned on simulated data to forecast weekly "
        "malaria cases at health facilities. Nothing is fitted to your data and no weather is needed. Each "
        "location is forecast from its last 256 weeks of cases, the total of the other locations with the same "
        "parent, and the time of the year. Fine-tuned and evaluated 12 weeks ahead."
    ),
    model_metadata=ModelMetadata(
        author="knutdrand",
        author_note=(
            "Fine-tuned on simulated data only. Beat zero-shot Timestral-5M on one weekly facility dataset; not "
            "yet evaluated through chap eval."
        ),
        author_assessed_status=AssessedStatus.red,
    ),
    period_type=PeriodType.weekly,
    required_covariates=[],
    allow_free_additional_continuous_covariates=False,
    min_prediction_periods=1,
    max_prediction_periods=F.MAX_HORIZON,
)

HIERARCHY = ArtifactHierarchy(
    name="timestral_malaria_facility",
    level_labels={0: "ml_training_workspace", 1: "ml_prediction"},
)

runner: FunctionalModelRunner[TimestralMalariaFacilityConfig] = FunctionalModelRunner(on_train=on_train, on_predict=on_predict)

# Uses the DATABASE_URL environment variable or data/chapkit.db; creates the directory if it is missing.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///data/chapkit.db")
if DATABASE_URL.startswith("sqlite") and ":///" in DATABASE_URL:
    Path(DATABASE_URL.split("///")[1]).parent.mkdir(parents=True, exist_ok=True)

app = (
    MLServiceBuilder(info=info, config_schema=TimestralMalariaFacilityConfig, hierarchy=HIERARCHY, runner=runner,
                     database_url=DATABASE_URL)
    .with_monitoring()
    .with_registration()  # see compose.yml for chap-core self-registration env vars
    .build()
)


if __name__ == "__main__":
    from chapkit.api import run_app

    run_app("main:app", reload=False, port=9090)
