"""Check class-balanced sketch geometry using recorded scalar operands."""

import csv
from decimal import Decimal, localcontext
import io
import json
import math
from pathlib import Path
import time
import tracemalloc


VERSION = "recorded_rfd_geometry_v1"
TOLERANCE = Decimal("1e-8")
INPUT_LIMIT = 4 * 1024 * 1024
OUTPUT_LIMIT = 256 * 1024
PYTHON_MEMORY_LIMIT = 8 * 1024 * 1024
PROCESS_COMMIT_LIMIT = 1024**3
FIELDS = ("beta", "QG_trace", "Delta_trace", "QG_F", "Delta_F", "QG_op", "Delta_op")


def expected_keys():
    return {(domain, seed, delay)
            for domain, first in (("Image", 64511), ("Audio", 64611), ("Text", 64611))
            for seed in range(first, first + 4) for delay in (4, 8)}


def finite_decimal(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Recorded operands must be finite")
    return result


def parse_rows(raw):
    if len(raw) > INPUT_LIMIT:
        raise ValueError("Recorded input exceeds the four-MiB limit")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(rows) != 24:
        raise ValueError("Expected all 24 recorded snapshot pairs")
    seen = set()
    for row in rows:
        key = row["domain"], int(row["seed"]), int(row["delay"])
        if key not in expected_keys() or key in seen:
            raise ValueError("Missing, duplicated or unexpected snapshot pair")
        seen.add(key)
        if finite_decimal(row["width"]) != 128 or finite_decimal(row["base_lambda"]) != 100:
            raise ValueError("Expected width 128 and common base ridge 100")
        for field in FIELDS:
            value = finite_decimal(row[field])
            if field in ("beta", "QG_F", "Delta_F", "QG_op", "Delta_op") and value < 0:
                raise ValueError("Corrections and norms must be nonnegative")
    if seen != expected_keys():
        raise ValueError("Incomplete recorded population")
    return sorted(rows, key=lambda row: (row["domain"], int(row["seed"]), int(row["delay"])))


def evaluate_row(row):
    with localcontext() as context:
        context.prec = 50
        values = {key: finite_decimal(row[key]) for key in FIELDS}
        beta = values["beta"]
        tests = (
            ("trace_loss", values["QG_trace"], 10 * beta, False),
            ("corrected_trace", values["Delta_trace"], -118 * beta, False),
            ("squared_frobenius_difference", values["Delta_F"]**2 - values["QG_F"]**2,
             108 * beta**2, False),
            ("uncorrected_operator_bound", values["QG_op"], 2 * beta, True),
            ("corrected_operator_bound", values["Delta_op"], beta, True),
        )
        result = {key: row[key] for key in ("domain", "seed", "delay", "width", "base_lambda")}
        result.update({key: str(value) for key, value in values.items()})
        for name, actual, predicted, upper_bound in tests:
            residual = actual - predicted
            scaled = residual / max(Decimal(1), abs(actual), abs(predicted))
            passed = scaled <= TOLERANCE if upper_bound else abs(scaled) <= TOLERANCE
            result.update({name + "_observed": str(actual), name + "_predicted": str(predicted),
                           name + "_residual": str(residual), name + "_scaled_residual": str(scaled),
                           name + "_pass": passed})
        for name, numerator, denominator in (
                ("operator_ratio", values["Delta_op"], values["QG_op"]),
                ("frobenius_ratio", values["Delta_F"], values["QG_F"])):
            result[name] = str(numerator / denominator) if denominator else ""
        return result


def process_memory():
    """Return measured process peaks on Windows; other hosts report no sample."""
    import sys
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    record = Counters()
    record.cb = ctypes.sizeof(record)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(record), record.cb):
        raise OSError(ctypes.get_last_error(), "Could not measure process memory")
    return {"peak_working_set_bytes": int(record.PeakWorkingSetSize),
            "peak_process_commit_bytes": int(record.PeakPagefileUsage)}


def run(input_dir, output, max_seconds=25):
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 25:
        raise ValueError("Reader time limit must be positive and at most 25 seconds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start, cpu_start = time.perf_counter(), time.process_time()
    tracemalloc.start()
    rows, results = [], []
    read_bytes = written_bytes = 0

    def guard():
        if time.perf_counter() - start > max_seconds:
            raise TimeoutError("Recorded-operand reader time limit reached")
        if tracemalloc.get_traced_memory()[1] > PYTHON_MEMORY_LIMIT:
            raise MemoryError("Recorded-operand Python allocation limit reached")
        memory = process_memory()
        if memory and memory["peak_process_commit_bytes"] > PROCESS_COMMIT_LIMIT:
            raise MemoryError("Recorded-operand process commit limit reached")

    def write(name, content):
        nonlocal written_bytes
        encoded = content.encode("utf-8")
        if written_bytes + len(encoded) > OUTPUT_LIMIT:
            raise ValueError("Recorded-operand output limit reached")
        with (output / name).open("xb") as stream:
            stream.write(encoded)
        written_bytes += len(encoded)

    try:
        path = Path(input_dir) / "snapshot_diagnostics_scalars.csv"
        if path.stat().st_size > INPUT_LIMIT:
            raise ValueError("Recorded input exceeds the four-MiB limit")
        with path.open("rb") as stream:
            raw = stream.read(INPUT_LIMIT + 1)
        read_bytes = len(raw)
        rows = parse_rows(raw)
        guard()
        for row in rows:
            results.append(evaluate_row(row))
            guard()
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
        write("pairs.csv", buffer.getvalue())
        groups = []
        for domain in ("Image", "Audio", "Text"):
            selected = [row for row in results if row["domain"] == domain]
            passes = [value for row in selected for key, value in row.items() if key.endswith("_pass")]
            equality_residuals = [abs(Decimal(row[name + "_scaled_residual"])) for row in selected
                                  for name in ("trace_loss", "corrected_trace", "squared_frobenius_difference")]
            group = {"domain": domain, "pairs": len(selected), "checks": len(passes),
                     "passed_checks": sum(passes), "max_equality_scaled_residual": str(max(equality_residuals))}
            for metric in ("operator_ratio", "frobenius_ratio"):
                values = [Decimal(row[metric]) for row in selected if row[metric]]
                group.update({metric + "_min": str(min(values)) if values else "",
                              metric + "_max": str(max(values)) if values else ""})
            groups.append(group)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
        write("summary.csv", buffer.getvalue())
        guard()
        passed = sum(row[key] for row in results for key in row if key.endswith("_pass"))
        report = {"version": VERSION, "status": "PASS" if passed == 120 else "NUMERICAL_INCONSISTENCY",
                  "pairs": len(results), "checks_attempted": len(results) * 5, "checks_passed": passed,
                  "decimal_precision": 50, "tolerance": str(TOLERANCE),
                  "input_file_bytes_read": read_bytes, "result_file_bytes_written": written_bytes,
                  "reader_pre_receipt_wall_seconds": time.perf_counter() - start,
                  "reader_pre_receipt_CPU_seconds": time.process_time() - cpu_start,
                  "peak_traced_Python_bytes": tracemalloc.get_traced_memory()[1],
                  "process_memory": process_memory(), "fits": 0, "solves": 0, "SVDs": 0,
                  "eigendecompositions": 0, "GPU": 0,
                  "scope": "Decimal consistency check of rounded recorded FP64 scalars; independent-data inference and PSD certification are outside these operands.",
                  "IO_scope": "Explicit input/result text bytes. Interpreter and standard-library startup IO and physical IO are unmeasured."}
        report["retained_output_bytes"] = written_bytes
        for _ in range(8):
            content = json.dumps(report, indent=2) + "\n"
            total = written_bytes + len(content.encode("utf-8"))
            if total == report["retained_output_bytes"]:
                break
            report["retained_output_bytes"] = total
        else:
            raise ValueError("Receipt size did not stabilize")
        write("receipt.json", content)
        assert report["retained_output_bytes"] == written_bytes
        return report
    except Exception as error:
        failure = {"version": VERSION, "status": "INCOMPLETE", "type": type(error).__name__,
                   "message": str(error), "input_file_bytes_read": read_bytes,
                   "pairs_completed": len(results), "partial_outputs_retained": True,
                   "reader_wall_seconds": time.perf_counter() - start,
                   "reader_CPU_seconds": time.process_time() - cpu_start}
        write("failure.json", json.dumps(failure, indent=2) + "\n")
        raise
    finally:
        tracemalloc.stop()
