"""Original recurrence, loaded from one TOML or a TOML/.eq/CSV set."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tsema import Model


def trajectory(model: Model) -> np.ndarray:
    """Solve the four-quarter recurrence on an explicit horizon."""
    return model.solve(start=(2020, 1), end=(2020, 4)).trajectory["out"].values


def main() -> None:
    """Show analytical equivalence across layouts and a relocated round-trip."""
    folder = Path(__file__).parent / "models"
    single = Model.from_file(folder / "single.toml")
    split = Model.from_file(folder / "split/model.toml")
    np.testing.assert_allclose(trajectory(single), [4, 6, 8, 10], atol=1e-9)
    np.testing.assert_allclose(trajectory(split), trajectory(single), atol=1e-9)
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "saved.toml"
        split.to_file(destination, layout="split")
        restored = Model.from_file(destination)
        np.testing.assert_allclose(trajectory(restored), trajectory(single), atol=1e-9)
    print("Quarterly response:", trajectory(single))


if __name__ == "__main__":
    main()
