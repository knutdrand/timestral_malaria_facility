"""A forecast for a small made-up country: two districts with three facilities each, three years of weeks."""

from datetime import date, timedelta

import numpy as np

import forecast

rng = np.random.default_rng(0)
weeks = [date(2022, 1, 3) + timedelta(weeks=i) for i in range(156)]
season = np.exp(1.5 * np.cos(2 * np.pi * (np.arange(156) / 52.18 - 0.8)))
cases = rng.poisson(np.array([40, 15, 5, 60, 20, 8])[:, None] * season[None, :]).astype(np.float32)
district = np.array([0, 0, 0, 1, 1, 1])

model = forecast.load()
q = forecast.quantiles(model, cases, district, weeks)  # rows: 6 facilities, then 2 districts
median = q[..., list(forecast.levels(model)).index(0.5)]
print("quantile levels:", forecast.levels(model))
print("median forecast, 12 weeks ahead, first facility:", median[0].round(1))
print("median forecast, 12 weeks ahead, first district:", median[6].round(1))
