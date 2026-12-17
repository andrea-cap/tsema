consumption = c0 + persistence*lag(consumption, 1) + propensity*lag(income, 1)
investment = i0 + accelerator*lag(income - lag(income, 1), 1)
income = consumption + investment + government
