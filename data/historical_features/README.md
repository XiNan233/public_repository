# Historical features for delayed classification

This directory provides the historical Image, Audio and Text feature inputs used in the study, as independent NumPy files. The stored training and validation rows are preserved exactly.

| Directory | Representation | Training rows | Validation rows | Width |
| --- | --- | ---: | ---: | ---: |
| `cifar100_dinov2` | CIFAR-100 / DINOv2 small | 40,000 | 10,000 | 384 |
| `esc50_ast` | Historical ESC-50 mirror / AST | 1,200 | 400 | 768 |
| `twenty_newsgroups_minilm` | Twenty Newsgroups / MiniLM | 9,051 | 2,263 | 384 |

Each directory contains:

```text
train/features.npy
train/labels.npy
validation/features.npy
validation/labels.npy
```

Features have dtype `float32`; labels have dtype `int64`. Load files with `numpy.load(path, allow_pickle=False)`. A row identifier is its zero-based position within the dataset and split. Training and validation row identifiers belong to separate namespaces. The 12 array files occupy 99,598,352 bytes in total.

The data cover the correction-matched comparison, five- and six-candidate ridge comparisons, and the fixed-policy repetitions on the same feature assets. Existing feature collisions and label conflicts remain part of the historical inputs. The Audio input is the historical mirror: its source correspondence contains 1,498 conditional assignments and 102 unresolved rows across the 1,600 supplied rows. The cleaned correspondence table is in `provenance/audio_source_correspondence.csv`; a conditional assignment does not certify original-waveform or encoder identity.

`data_manifest.json` describes the arrays and recorded encoders. `configs/` supplies the corresponding principal-runner configurations. `protocols/fixed_policy_repetition.json` records the additional seeds and fixed readout choices as a protocol description. Instructions and execution coverage are in [REPRODUCING.md](REPRODUCING.md).

Dataset and model rights are listed in [SOURCES_AND_LICENSES.md](SOURCES_AND_LICENSES.md). The software repository's BSD licence does not apply to these third-party data. Test arrays, raw media, encoder weights and historical learner checkpoints are not included.
