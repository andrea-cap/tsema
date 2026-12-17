"""Select, update and transform immutable labelled series."""

from tsema import Dataset, Scenario, Series, Update


def main() -> None:
    """Print a source series and a separate immutable scenario."""
    activity = Series(
        [3, 5, 7, 9], start=(2012, 2), freq="Q", metadata={"unit": "index"}
    )
    data = Dataset({"activity": activity})
    changed = data.apply_scenario(
        Scenario((Update("activity", (2012, 3), (2012, 4), values=6),))
    )
    assert data["activity"].values.tolist() == [3, 5, 7, 9]
    assert changed["activity"].values.tolist() == [3, 6, 6, 9]
    assert activity.difference().values.tolist() == [2, 2, 2]
    print("Original")
    print(data["activity"])
    print("Scenario")
    print(changed["activity"])
    print("Differences:", activity.difference().values.tolist())


if __name__ == "__main__":
    main()
