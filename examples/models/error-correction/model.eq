y = lag(y, 1) + adjustment*(lag(y, 1) - long_run*lag(x, 1)) + short_run*(x - lag(x, 1))
