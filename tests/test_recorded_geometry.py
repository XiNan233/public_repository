"""Scalar-reader tests use synthetic operands, not the research table."""

import csv
from decimal import Decimal, localcontext
import io
import unittest

from delayed_readouts.recorded_geometry import evaluate_row, expected_keys, finite_decimal, parse_rows


def fixture_row(domain="Image", seed=64511, delay=4, beta="1"):
    with localcontext() as context:
        context.prec = 50
        b = Decimal(beta)
        return dict(domain=domain, seed=str(seed), delay=str(delay), width="128", base_lambda="100",
                    beta=beta, QG_trace=str(10*b), Delta_trace=str(-118*b),
                    QG_F=str(Decimal(20).sqrt()*b), Delta_F=str(Decimal(128).sqrt()*b),
                    QG_op=str(2*b), Delta_op=str(b))


def encode(rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


class RecordedGeometryTests(unittest.TestCase):
    def test_synthetic_equalities_and_bounds(self):
        result = evaluate_row(fixture_row())
        self.assertEqual(sum(value for key, value in result.items() if key.endswith("_pass")), 5)

    def test_zero_correction_has_undefined_norm_ratios(self):
        result = evaluate_row(fixture_row(beta="0"))
        self.assertEqual(result["operator_ratio"], "")
        self.assertEqual(result["frobenius_ratio"], "")
        self.assertTrue(result["squared_frobenius_difference_pass"])

    def test_failed_identity_is_retained(self):
        row = fixture_row()
        row["QG_trace"] = "11"
        result = evaluate_row(row)
        self.assertFalse(result["trace_loss_pass"])
        self.assertEqual(result["trace_loss_residual"], "1")
        self.assertTrue(result["corrected_operator_bound_pass"])

    def test_complete_population_is_required(self):
        rows = [fixture_row(domain, seed, delay) for domain, seed, delay in sorted(expected_keys())]
        self.assertEqual(len(parse_rows(encode(rows))), 24)
        with self.assertRaises(ValueError):
            parse_rows(encode(rows[:-1]))
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            parse_rows(encode(rows))

    def test_wrong_regime_is_rejected(self):
        rows = [fixture_row(domain, seed, delay) for domain, seed, delay in sorted(expected_keys())]
        rows[0]["width"] = "64"
        with self.assertRaises(ValueError):
            parse_rows(encode(rows))

    def test_nonfinite_operands_are_rejected(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                finite_decimal(value)


if __name__ == "__main__":
    unittest.main()
