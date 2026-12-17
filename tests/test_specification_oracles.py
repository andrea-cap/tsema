"""Check original analytical expectations, not a production implementation.

Origin: original mathematical problems authored for tsema.
Inputs and expectations follow exact arithmetic on original analytical examples.
No old framework, numerical fixture, model file or dataset is imported.
"""

import datetime as dt
import unittest
from fractions import Fraction as F


class SpecificationOracles(unittest.TestCase):
    """Independent rational-arithmetic checks of the reference cases."""

    def test_a01_ols(self):
        """A01: normal identities verify coefficients, residuals and covariance."""
        x = [-3, -1, 1, 3]
        y = [-4, -1, 3, 8]
        intercept, slope = F(3, 2), F(2)
        errors = [v - intercept - slope * u for u, v in zip(x, y, strict=True)]
        self.assertEqual(errors, [F(1, 2), F(-1, 2), F(-1, 2), F(1, 2)])
        self.assertEqual(sum(errors), 0)
        self.assertEqual(sum(u * e for u, e in zip(x, errors, strict=True)), 0)
        sse = sum(e * e for e in errors)
        variance = sse / (len(x) - 2)
        self.assertEqual(sse, 1)
        self.assertEqual(variance / len(x), F(1, 8))
        self.assertEqual(variance / sum(u * u for u in x), F(1, 40))

    def test_a02_restricted_fit(self):
        """A02: fixed slope leaves one free parameter and SSE=21."""
        x, y = [-3, -1, 1, 3], [-4, -1, 3, 8]
        slope = F(1)
        intercept = sum(F(v) - slope * u for u, v in zip(x, y, strict=True)) / 4
        errors = [F(v) - intercept - slope * u for u, v in zip(x, y, strict=True)]
        sse = sum(e * e for e in errors)
        self.assertEqual(intercept, F(3, 2))
        self.assertEqual(sse, 21)
        self.assertEqual((sse / 3) / 4, F(7, 4))

    def test_a03_iv(self):
        """A03: exactly identified moment conditions yield the proposed IV fit."""
        z, x, y = [-3, -1, 1, 3], [-2, 0, 1, 5], [-5, 2, 4, 11]
        slope = F(sum(a * b for a, b in zip(z, y, strict=True))) / sum(
            a * b for a, b in zip(z, x, strict=True)
        )
        intercept = F(sum(y), 4) - slope * F(sum(x), 4)
        self.assertEqual((intercept, slope), (F(8, 11), F(25, 11)))
        errors = [F(v) - intercept - slope * u for u, v in zip(x, y, strict=True)]
        self.assertEqual(sum(errors), 0)
        self.assertEqual(sum(a * e for a, e in zip(z, errors, strict=True)), 0)

    def test_a04_polynomial_lags(self):
        """A04: scaled basis coefficients (2,-1) expand to (2,3/2,1)."""
        beta = [F(2) - F(j, 2) for j in range(3)]
        self.assertEqual(beta, [F(2), F(3, 2), F(1)])
        self.assertEqual(sum(b * x for b, x in zip(beta, [3, 2, 1], strict=True)), 10)

    def test_a05_dynamic_static(self):
        """A05: observed lag 7 changes only the second static observation."""
        phi, initial = F(2, 5), F(5)
        first = phi * initial + 2
        dynamic_second = phi * first + 3
        static_second = phi * 7 + 3
        self.assertEqual((first, dynamic_second), (F(4), F(23, 5)))
        self.assertEqual((first, static_second), (F(4), F(29, 5)))

    def test_a06_simultaneous_and_sensitivity(self):
        """A06: solution and implicit derivative satisfy original equations."""
        a, b = F(3, 10), F(1, 5)
        determinant = 1 - a * b
        y, z = (2 + a) / determinant, (2 * b + 1) / determinant
        self.assertEqual((y, z), (F(115, 47), F(70, 47)))
        self.assertEqual(y - a * z - 2, 0)
        self.assertEqual(z - b * y - 1, 0)
        inverse = (
            (1 / determinant, a / determinant),
            (b / determinant, 1 / determinant),
        )
        self.assertEqual(inverse, ((F(50, 47), F(15, 47)), (F(10, 47), F(50, 47))))
        for col in range(2):
            self.assertEqual(inverse[0][col] - a * inverse[1][col], int(col == 0))
            self.assertEqual(inverse[1][col] - b * inverse[0][col], int(col == 1))

    def test_a07_lead_boundary(self):
        """A07: terminal value 8 determines the two-period backward solution."""
        second = F(1, 4) * 8 + 3
        first = F(1, 4) * second + 2
        self.assertEqual((first, second), (F(13, 4), F(5)))

    def test_a08_ar_forecast(self):
        """A08: stable AR(1) disturbance with zero future innovation."""
        first = F(2, 5) * 2
        second = F(2, 5) * first
        self.assertEqual((first, second), (F(4, 5), F(8, 25)))

    def test_a09_uniform_moments(self):
        """A09: exact affine uniform moments, not estimated sample moments."""
        lower, upper = F(-2), F(2)
        mean = F(5) + 2 * (lower + upper) / 2
        variance = 4 * (upper - lower) ** 2 / 12
        self.assertEqual((mean, variance), (F(5), F(16, 3)))

    def test_a10_target(self):
        """A10: direct inversion attains the target without a solver oracle."""
        instrument = (F(11) - 2) / F(3, 2)
        self.assertEqual(instrument, 6)
        self.assertEqual(F(3, 2) * instrument + 2 - 11, 0)

    def test_a11_policy_optimum_and_sampled_best(self):
        """A11: completed square bounds every feasible candidate by 9/4."""
        optimum = F(3, 2)
        self.assertEqual(3 * optimum - optimum**2, F(9, 4))
        candidates = [F(0), F(1), F(2), F(4)]
        for value in candidates:
            objective = 3 * value - value**2
            self.assertEqual(F(9, 4) - objective, (value - optimum) ** 2)
        self.assertEqual(max(3 * u - u**2 for u in candidates), 2)

    def test_a12_aggregation(self):
        """A12: complete equal-duration abstract periods have exact reductions."""
        values = [F(3), F(5), F(7)]
        self.assertEqual(sum(values), 15)
        self.assertEqual(sum(values) / len(values), 5)
        self.assertEqual(values[-1], 7)

    def test_calendar_reference_boundaries(self):
        """V02 reference: leap century and actual ISO week-year boundaries."""
        self.assertEqual(
            dt.date(2000, 2, 28) + dt.timedelta(days=1), dt.date(2000, 2, 29)
        )
        self.assertEqual(
            dt.date(2100, 2, 28) + dt.timedelta(days=1), dt.date(2100, 3, 1)
        )
        self.assertEqual(
            dt.date.fromisocalendar(2020, 53, 1) + dt.timedelta(weeks=1),
            dt.date.fromisocalendar(2021, 1, 1),
        )


if __name__ == "__main__":
    unittest.main()
