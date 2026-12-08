# How the weights were made

The weights in `../weights` come from two steps: simulate weekly facility data, then fine-tune Timestral-5M on
it. No real case counts are involved in either.

```bash
cd training
uv sync
uv run python simulate.py worlds --n-worlds 1500 --jobs 10   # about 200 MB, a few minutes
uv run python train.py worlds run --steps 1500               # a few minutes on a GPU or an Apple M-series
```

`run/` then holds `config.json` and `model.safetensors`, the same files as `../weights`. With the default
settings and seed, `simulate.py` writes the worlds the published weights were trained on and `train.py` draws
the same training windows. The weights still differ slightly between runs and machines, because the model's
dropout is not seeded and devices round differently. Two runs with different seeds score within about 0.005 of
each other (see Scores in the main README).

## Simulated worlds (`simulate.py`, `ranges.yaml`)

A world is a made-up country of 8 districts and 240 facilities over 260 weeks, from
[malaria-sim](https://github.com/dhis2-chap/malaria-sim)'s latent pipeline:

- **Incidence:** every district has a curve, a yearly season plus anomalies that persist for months and are
  partly shared between the districts. The season's peak falls anywhere in the year. No weather and no
  transmission model is involved.
- **Facilities:** each has its own level, from a handful to hundreds of cases a year, and follows its district's
  curve.
- **Reporting:** missed weeks, outages of several months, facilities that start late or close, test stockouts,
  drift and sudden shifts in recording, outliers, and count noise. A week without a report is zero.

Every world draws its parameters uniformly from the ranges in `ranges.yaml`, so the worlds differ widely in how
seasonal, how noisy and how badly reported they are. To train for a different setting, edit the ranges and pass
the file with `--ranges`.

## Fine-tuning (`train.py`)

- **Windows:** a random series of a random world at a random week; 30% are district totals, the rest facilities.
- **Inputs:** up to 256 weeks of the series (at least 26), its companion (for a facility the rest of its
  district, for a district the rest of the country) as a past covariate, and the sine and cosine of the position
  in the year as known covariates.
- **Target and loss:** the next 12 weeks; pinball loss over the 21 quantiles, on counts divided by the mean
  level of the context.
- **Optimiser:** AdamW, learning rate 5e-5 with 100 warm-up steps and cosine decay, weight decay 0.01, batch 64,
  gradient clipping at 1, all weights trained, 1,500 steps.

`--base mistralai/Timestral-28M` fine-tunes a larger model the same way.

## Scoring on your own data (`evaluate.py`)

```bash
uv run python evaluate.py cases.csv --parents parents.csv --models run ../weights
```

`cases.csv` has `location`, `time_period` (`2024-W07`) and `disease_cases`; `parents.csv` has `location` and
`parent`. It forecasts 12 weeks ahead from an origin every 4 weeks over the last year of the data and prints the
weighted quantile loss and the coverage of the 80% interval, for the locations and for their districts, beside
zero-shot Timestral and the same week a year earlier.

## Licences

malaria-sim is AGPL-3.0-or-later. The Timestral weights, and anything fine-tuned from them, are under Mistral
AI's Modified MIT licence (`../weights/LICENSE`).
