# Timestral-5M for weekly malaria cases at health facilities

Mistral AI's [Timestral-5M](https://huggingface.co/mistralai/Timestral-5M) fine-tuned to forecast weekly malaria
cases at health facilities and their districts, 12 weeks ahead, as quantiles.

- **Training data:** simulated only. The model was fine-tuned on 1,500 simulated countries, each with 8 districts
  and 240 facilities. A district's incidence has a season, whose peak falls anywhere in the year, and anomalies
  that last for months. Facilities differ in size and report with the usual problems: missed weeks, outages, late
  starts, closures, stockouts, level shifts and outliers. No real case counts were used in training.
- **Nothing is fitted to your data.** The model reads the history and forecasts.
- **Inputs:** weekly counts per facility (zero for a week without a report), each facility's district, and the
  dates of the weeks. No weather or population data.
- **What the model reads for a series:** its last 256 weeks, one companion series (for a facility the rest of its
  district, for a district the rest of the country) and the position in the year.
- **Forecasts:** 21 quantiles (0.01, 0.05, ..., 0.95, 0.99) for each of the next 12 weeks, for every facility and
  every district. A forecast is capped at 10 times the series' highest count in the history. The code accepts
  horizons of 1 to 32 weeks, but the model was fine-tuned and scored at 12.
- **What is forecast:** the count as it is reported, with its gaps, not the true number of cases.

## Run as a chapkit service

The repository is a [chapkit](https://dhis2-chap.github.io/chapkit) model service, so chap can train (a no-op)
and predict with it over HTTP.

```bash
uv sync
uv run python main.py            # http://localhost:9090, API docs at /docs
uv run chapkit test              # end-to-end smoke test against the running service
```

or with Docker, either built here or pulled from GHCR:

```bash
docker compose up --build
docker run -p 9090:8000 ghcr.io/knutdrand/timestral_malaria_facility:latest
```

- **Data:** weekly `time_period` (`2024-W07`), `location` and `disease_cases`. A missing count is read as zero.
  Other columns are ignored.
- **Districts:** a location's district is its `parent`, either a column of the data or a property of the
  geojson features. Without it, all locations are treated as one district. With district-level data, leave
  `parent` out: the companion of a district is then the rest of the country, as in training.
- **Future periods:** taken as the weeks that follow the history, at most 32.
- **Output:** for every location and future week, 100 samples (`sample_0` to `sample_99`): the forecast
  quantiles interpolated to the levels 0.01 to 0.99. The service forecasts the locations it is given; it does
  not add rows for the districts.

To register with chap-core on startup, set `SERVICEKIT_ORCHESTRATOR_URL` (see `compose.yml`).

## Use from Python

```bash
uv run python example.py
```

```python
import forecast

model = forecast.load()
q = forecast.quantiles(model, cases, district, week_starts)  # (facilities + districts, 12, 21)
```

`cases` is `(facilities, weeks)`, `district` gives each facility's district as an index, and `week_starts` are
the first days of the weeks. The rows of `q` are the facilities, then the districts.

The forecast runs one decode block of `TimestralModel.predict_block`, as in training, without the mirrored
averaging of the released `TimestralForecaster.forecast`. It uses private methods of the `timestral` package, so
the package is pinned to one commit in `pyproject.toml`.

## Training

`training/` holds the whole pipeline behind the weights: the simulation of the training data, the fine-tuning,
and a script to score a model on your own weekly data. See [training/README.md](training/README.md).

## Scores

Scored on a real weekly dataset of nearly 2,000 facilities in about 80 districts that was not used in training, over two
years, 12 weeks ahead from an origin every 4 weeks. The score is the weighted quantile loss (lower is better).

| | Year 1, facilities | Year 1, districts | Year 2, facilities | Year 2, districts |
|---|---|---|---|---|
| Same week a year earlier | 0.911 | 0.520 | 1.731 | 1.092 |
| Timestral-5M, zero-shot | 0.619 | 0.321 | 0.728 | 0.454 |
| This model | 0.519 | 0.299 | 0.637 | 0.376 |

The training recipe (model size, inputs, number of steps) was chosen on year 1, so that year's figures are
optimistic. Two training runs that differ only in the seed differ by about 0.005. The 80% intervals cover 81-86%
of the counts.

## Limits

- One country's data is behind the scores. The model has not been tested elsewhere, and not yet through
  `chap eval`.
- Rainfall and temperature are not used. In our tests on the scoring dataset they did not improve the forecasts.

## Licence

The code is under the [MIT licence](LICENSE). The weights are not:

The weights in `weights/` are a modification of Mistral AI's Timestral-5M and stay under its
[Modified MIT licence](weights/LICENSE) (attribution notice: 2026 - Mistral AI). In particular, you may not use
them if the global consolidated monthly revenue of your company or employer exceeds $20 million, unless Mistral AI
grants you a commercial licence. The `timestral` package is Apache 2.0.
