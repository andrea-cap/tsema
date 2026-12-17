"""Original leap-February flow conservation and typed calendar exchange."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tsema import (
    Calendar,
    Dataset,
    PeriodIndex,
    Series,
    read_csv,
    resample,
    write_csv,
)


def main():
    days = Series(
        np.arange(1, 30),
        index=PeriodIndex(Calendar.gregorian_day(), date(2032, 2, 1), 29),
    )
    partitions = resample(days, calendar=Calendar.month_partition(3), reduction="sum")
    np.testing.assert_allclose(partitions.values, [55, 155, 225])
    month = resample(partitions, calendar=Calendar.fixed(12), reduction="sum")
    assert month.values.tolist() == [435.0]
    with TemporaryDirectory() as temporary:
        path = write_csv(Dataset({"flow": partitions}), Path(temporary) / "flow.csv")
        restored = read_csv(path)["flow"]
        assert restored.calendar == partitions.calendar
        np.testing.assert_array_equal(restored.values, partitions.values)
    print("Civil partition totals:", partitions.values.tolist())
    print("Monthly total:", month.values[0])


if __name__ == "__main__":
    main()
