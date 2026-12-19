# Measuring the Image initializer

This example measures a live, fixed-capacity RFD learner for the CIFAR-100 / DINOv2 stream at seed 64511 and delay four. The boundary is immediately after the 40 warm calibration entries are inserted and before episode zero delivers the 40 warm fitting rows to the readout. The fitted-data count and pending queue are both zero at that instant. The warm fitting rows have already set the feature standardizer.

## Run the capture

From the source distribution root, with its Python dependencies installed, run

```sh
python -B analyses/resource_windows/image_capture/capture.py --output my_image_initial.json
```

Use a new output filename. Omit `--output` to print the measurement. If the historical feature distribution is unpacked separately, append `--data-root /path/to/historical_features`. This directory supplies `configs/cifar100_matched.json` and the two files `cifar100_dinov2/train/features.npy` and `cifar100_dinov2/train/labels.npy`. The included [example measurement](example_measurement.json) reports one capture with the same initializer, serializer and size counters.

The program uses the complete 40,000-row training label vector to obtain the original class roles and training-row permutations. From the memory-mapped feature file it indexes 40 distinct rows for the scaler and another 40 for calibration, covering 122,880 bytes of FP32 feature values. The label payload is 320,000 bytes. These are input-array payloads. Filesystem headers, page reads and physical I/O have different sizes. The measured subset's row IDs are included in the result.

## What the program measures

The initializer uses the released stream implementation to create the projection, fixed-row RFD head, rejection moments, warm scaler, delayed-feedback queue and populated calibration ring. A slots-based public object retains these objects along with the original protocol fields, including class incorporation, counters, empty auxiliary arrays and accounting settings. Each old class uses its own deterministic training-row draw, which precedes that class's evaluation-panel draw in the published schedule. All inputs for this boundary come from training. [Stream initializer](../../../delayed_readouts/stream.py) · [Schedule](../../../delayed_readouts/protocol.py) · [RFD implementation](../../../delayed_readouts/heads.py)

The capture measures the live logical and CPython resident sizes, serializes this learner in memory with pickle protocol 5, restores that newly created byte string, and measures both sizes again. It follows NumPy array bases and backing buffers to count unique allocations. In the logical measure each NumPy reference carries the study's 384-byte header allowance. The resident measure uses the runtime's unique object and array-header sizes. The program compares all restored scalar and array values and records a single restoration result. Each numeric inventory entry gives the field name, shape, dtype and bytes. It groups these allocations into six categories and calculates the charge as the largest of the five sizes plus 4,096 bytes. The recorded run checked array contents internally by digest. The runnable script uses direct array equality.

## Measured comparison

The historical comparison point is the initializer of case `R003`, point `P000245`. The following comparison used that published scalar record after capturing the live object. The capture program takes the feature inputs and protocol alone. [Archived accounting observations](../data/points.csv)

| Measure in bytes | Fresh public initializer | Archived initializer | Fresh minus archived |
|---|---:|---:|---:|
| Logical | 1,450,916 | 1,450,916 | 0 |
| Resident | 1,443,033 | 1,443,033 | 0 |
| Restored logical | 1,450,916 | 1,450,916 | 0 |
| Restored resident | 1,451,648 | 1,451,648 | 0 |
| Serialized learner | 1,440,866 | 1,440,878 | −12 |
| Charged size | 1,455,744 | 1,455,744 | 0 |

The fresh learner owns 1,439,256 numeric bytes. The restored resident measure adds 12,392 bytes of overhead. The 4,096-byte allowance gives the displayed charge and leaves 903,552 bytes under the 2,359,296-byte threshold. The archived per-array-category table uses the final observation tied with the initializer for this case. [Archived category breakdown](../data/image_fixed_rfd_peak_components.csv)

The recorded execution used 64-bit, little-endian CPython 3.12.4 and NumPy 2.2.6 on Windows 11 AMD64. The result records the OS build, package versions and time for initializer construction and measurement. Timing excludes interpreter and import startup and JSON output. The example performs one account, zero readout updates, zero predictions and zero episodes.

The historical experiment used its own learner and head classes. The public initializer and released modules have different pickle class identities. Serialized contents differ in length by twelve bytes on this runtime, ruling out byte-identical historical serialization. Python, NumPy, object layout and module names can affect resident or serialized sizes on another installation. This capture establishes a fresh measurement at one Image boundary. The full-trajectory window and peak-crossing analyses use the archived scalar observations in the parent directory.
