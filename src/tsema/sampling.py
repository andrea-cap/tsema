"""Generate explicit random, antithetic or Sobol shock arrays.

Generated values are standard normal or uniform coordinates. Reshaping fixes
the sample/period/channel order; transformations, dependence and QMC assumptions
remain visible before arrays are passed to run_experiment.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, qmc

from .errors import ModelValidationError
from .numerics import FloatArray, frozen_array


@dataclass(frozen=True, slots=True)
class ShockDraws:
    """Immutable samples-by-periods-by-channels values and generation settings.

    Attributes
    ----------
    values : ndarray
        Immutable shock array with shape (samples, periods, channels).
    method : str
        Recorded draw design: "random", "antithetic" or "sobol".
    distribution : str
        Recorded standard shock distribution, "normal" or "uniform".
    scramble : bool
        Scramble a Sobol design using the explicit generator.
    endpoint : str
        Inverse-CDF endpoint policy: "raise" or "clip".
    rng_state_sha256 : str
        Digest of the generator state used to identify the random input.
    """

    values: FloatArray
    method: str
    distribution: str
    scramble: bool
    endpoint: str
    rng_state_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", frozen_array(self.values))


def sample_shocks(
    samples: int,
    *,
    periods: int = 1,
    channels: int = 1,
    rng: np.random.Generator,
    method: str = "random",
    distribution: str = "normal",
    scramble: bool = True,
    endpoint: str = "raise",
    memory_budget_bytes: int = 256 * 1024**2,
) -> ShockDraws:
    """Generate standard shock coordinates with an explicit random generator.

    Parameters
    ----------
    samples : int
        Positive number of realizations to generate.
    periods : int, optional
        Positive number of periods per realization. Default is 1.
    channels : int, optional
        Number of jointly generated shock coordinates per period. Default is 1.
    rng : numpy.random.Generator
        Explicit NumPy Generator. Its state advances when draws are generated.
    method : str, optional
        Draw design: "random", "antithetic" or "sobol". Default is 'random'.
    distribution : str, optional
        Standard shock distribution: "normal" or "uniform". Default is
        'normal'.
    scramble : bool, optional
        Scramble a Sobol design using the explicit generator. Default is True.
    endpoint : str, optional
        Inverse-CDF endpoint policy: "raise" or "clip". Default is 'raise'.
    memory_budget_bytes : int, optional
        Budget for planned numerical buffers in bytes; not a hard cap on
        process RSS or sparse factor fill-in. Default is 256 * 1024 ** 2.

    Returns
    -------
    ShockDraws
        Immutable draws with shape (samples, periods, channels) and recorded
        generation settings.

    Notes
    -----
    Antithetic samples must be even; their second half complements the first.
    Sobol samples must be a power of two, with dimension periods*channels.
    Normal inverse-CDF endpoints raise unless endpoint='clip' explicitly requests
    clipping to [eps/2,1-eps/2]. QMC/paired draws do not imply iid Monte Carlo
    standard errors. For dependence, transform values explicitly before passing
    them to run_experiment(draws=...). The generator advances, including scrambling.
    """
    if any(
        type(v) is not int or v < 1
        for v in (samples, periods, channels, memory_budget_bytes)
    ):
        raise ModelValidationError(
            "draw dimensions and memory budget must be positive integers"
        )
    if (
        not isinstance(rng, np.random.Generator)
        or method not in {"random", "antithetic", "sobol"}
        or distribution not in {"normal", "uniform"}
    ):
        raise ModelValidationError("invalid draw generator, method or distribution")
    if type(scramble) is not bool or endpoint not in {"raise", "clip"}:
        raise ModelValidationError("invalid Sobol scrambling or endpoint policy")
    if method != "sobol" and not scramble:
        raise ModelValidationError("scramble=False applies only to Sobol")
    if endpoint == "clip" and (distribution != "normal" or method != "sobol"):
        raise ModelValidationError(
            "endpoint clipping applies only to Sobol normal draws"
        )
    if 32 * samples * periods * channels > memory_budget_bytes:
        raise ModelValidationError("shock draw workspace exceeds memory budget")
    if method == "antithetic" and samples % 2:
        raise ModelValidationError("antithetic samples must be even")
    if method == "sobol" and (samples & (samples - 1) or periods * channels > 21201):
        raise ModelValidationError(
            "Sobol requires power-of-two samples and dimension <=21201"
        )
    state = hashlib.sha256(repr(rng.bit_generator.state).encode()).hexdigest()
    if method == "sobol":
        # Support the declared SciPy 1.14 minimum and its public SPEC-007 successor.
        keyword = "rng" if "rng" in inspect.signature(qmc.Sobol).parameters else "seed"
        child = np.random.default_rng(int(rng.integers(0, 2**63)))
        engine = qmc.Sobol(periods * channels, scramble=scramble, **{keyword: child})
        values = engine.random_base2(samples.bit_length() - 1)
        if distribution == "normal":
            if endpoint == "raise" and np.any((values <= 0) | (values >= 1)):
                raise ModelValidationError(
                    "normal Sobol draw reached an inverse-CDF endpoint; select endpoint='clip' explicitly"
                )
            if endpoint == "clip":
                values = np.clip(
                    values, np.finfo(float).eps / 2, 1 - np.finfo(float).eps / 2
                )
            values = norm.ppf(values)
    else:
        count = samples // 2 if method == "antithetic" else samples
        values = (
            rng.standard_normal((count, periods * channels))
            if distribution == "normal"
            else rng.random((count, periods * channels))
        )
        if method == "antithetic":
            values = np.concatenate(
                [values, -values if distribution == "normal" else 1 - values]
            )
    return ShockDraws(
        values.reshape(samples, periods, channels),
        method,
        distribution,
        scramble,
        endpoint,
        state,
    )
