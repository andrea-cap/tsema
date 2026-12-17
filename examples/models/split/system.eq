# Same expression grammar as TOML; no additional numerical semantics.
out = (
    a + persistence * lag(out, 1)
    + driver
)
