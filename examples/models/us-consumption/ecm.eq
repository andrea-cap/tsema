consumption = lag(consumption, 1) + a + adjustment*(lag(consumption, 1) - long_run_intercept - long_run*lag(income, 1)) + short_run*(income - lag(income, 1))
