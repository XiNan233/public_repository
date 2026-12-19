"""Standard-library CSV execution and exact scalar serialization helpers."""
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
import time
import tracemalloc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else sum(values, Fraction(0)) / len(values)


def fraction_fields(name, value):
    return {name + "_n": "NULL" if value is None else value.numerator,
            name + "_d": "NULL" if value is None else value.denominator}


def write_tables(output, tables):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    total = 0
    for name, rows in tables.items():
        if not rows:
            continue
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = stream.getvalue().encode("utf-8")
        with (output / name).open("xb") as handle:
            total += handle.write(payload)
    return total


class CsvRun:
    """Measured logical payload I/O and cooperative elapsed-time limit.

    Python startup, filesystem metadata, physical disk I/O and energy are outside
    these counters. New policy selection is fitting; ridge/encoder refits are not
    performed by either CSV method. Traced allocations are not process RAM.
    """
    def __init__(self, input_dir, max_seconds=120):
        self.input_dir = Path(input_dir)
        self.max_seconds = max_seconds
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.input_bytes = 0
        self.stage_seconds = {}
        self.owns_trace = not tracemalloc.is_tracing()
        if self.owns_trace:
            tracemalloc.start()

    require = staticmethod(require)

    def check_time(self):
        require(time.perf_counter() - self.started < self.max_seconds,
                "Cooperative CSV analysis deadline exceeded; no automatic retry")

    check = check_time

    def rows(self, name, required=()):
        payload = (self.input_dir / name).read_bytes()
        self.input_bytes += len(payload)
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)), "Unique CSV header")
        require(set(required).issubset(reader.fieldnames), "Required CSV columns")
        for index, row in enumerate(reader, 1):
            if index % 256 == 0:
                self.check_time()
            require(None not in row and None not in row.values(), "Complete CSV row")
            yield row

    def read_csv(self, input_dir, name, required):
        require(Path(input_dir) == self.input_dir, "One declared input directory")
        return self.rows(name, required)

    def costs(self, policy_selections, gate_tables=0, gate_rules=0):
        current, peak = tracemalloc.get_traced_memory()
        return dict(wall_seconds=time.perf_counter()-self.started,
                    process_cpu_seconds=time.process_time()-self.cpu_started,
                    measured_input_payload_bytes=self.input_bytes,
                    tracemalloc_current_bytes=current, tracemalloc_peak_bytes=peak,
                    policy_selections=policy_selections, fitting_class_gate_tables=gate_tables,
                    fitting_class_gate_rules=gate_rules, ridge_or_encoder_model_fits=0,
                    solves=0, SVDs=0, GPU_work=0)

    def close(self):
        if self.owns_trace:
            tracemalloc.stop()
