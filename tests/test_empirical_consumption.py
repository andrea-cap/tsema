"""Offline public-data provenance, forecast losses and optional ECM diagnostics."""

import hashlib

import numpy as np
import pytest

from examples.us_consumption import FILES, empirical_ecm, evaluate, observations


def test_pinned_public_data_labels_and_checksum():
    assert (
        hashlib.sha256((FILES / "data.csv").read_bytes()).hexdigest()
        == "b175e49d57941262b6ed6cccacd2052020bc43bdcf864ea9a49a111d0fe9513c"
    )
    data = observations()
    assert tuple(data) == ("consumption", "income")
    assert len(data["consumption"]) == 203
    assert data["income"].start == (1959, 1) and data["income"].end == (2009, 3)
    assert (np.exp(data["consumption"].values) > 0).all()


def test_us_backtests_have_common_origins_and_show_a_benchmark_win():
    ex_ante, ex_post = evaluate("ex_ante"), evaluate("ex_post")
    assert len(ex_ante.parameters) == 72 and tuple(ex_ante.parameters) == tuple(
        ex_post.parameters
    )
    assert next(iter(ex_ante.parameters)).label == (1990, 4)
    assert tuple(ex_ante.parameters)[-1].label == (2008, 3)

    def metric(result, method, horizon):
        return next(
            r for r in result.accuracy.rows if r[0] == method and r[2] == horizon
        )

    for report in (ex_ante, ex_post):
        assert {r[3] for r in report.accuracy.rows} == {72}
    # Assert meaningful findings from the pinned sample, not that complex models always win.
    assert metric(ex_ante, "naive", 3)[-1] < metric(ex_ante, "model", 3)[-1]
    assert metric(ex_ante, "naive", 3)[-2] < metric(ex_ante, "model", 3)[-2]
    assert metric(ex_post, "model", 1)[-1] < metric(ex_ante, "model", 1)[-1]
    np.testing.assert_allclose(
        metric(ex_ante, "model", 1)[-2:], [0.4304, 0.5368], atol=5e-5
    )


def test_optional_empirical_ecm_assesses_hypotheses_instead_of_assuming_them():
    pytest.importorskip("statsmodels")
    report = empirical_ecm()
    assert len(report["fitted"].equations["consumption"].residuals) == 127
    assert report["cointegration"].pvalue > 0.1
    assert report["serial_correlation"].lmpval < 0.05
    assert report["heteroskedasticity"][1] < 0.05
    assert report["adf_consumption"].pvalue > 0.1 and report["adf_income"].pvalue > 0.1
    assert (
        report["adf_dconsumption"].pvalue < 0.01 and report["adf_dincome"].pvalue < 0.01
    )
    np.testing.assert_allclose(report["long_run"], [-0.00128037, 0.98550178], atol=1e-7)


def test_empirical_output_qualifies_classical_and_two_step_inference():
    import subprocess
    import sys

    pytest.importorskip("statsmodels")
    script = FILES.parents[1] / "us_consumption.py"
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-W",
            "error::FutureWarning",
            str(script),
            "--ecm",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "relaxes normality, not serial independence" in result.stdout
    assert "first-stage long-run relation is treated as fixed" in result.stdout
    assert "adjustment-coefficient p-value is NOT a cointegration test" in result.stdout
    assert "limit nominal coefficient p-values" in result.stdout
    assert "Sample: (1959, 2) / (1990, 4)" in result.stdout
