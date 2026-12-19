# Data Acquisition and Representations

The historical training and validation representations used in the article are included under `data/historical_features/`. They can be loaded directly without raw-media acquisition or encoder extraction. See that directory's manifest, source notices and the [replay validation](REPLAY_VALIDATION.md). The procedures below describe the separate route for extracting new representations.

The source-separated sensor study has its own [DSADS feature and membership guide](DSADS.md), ten NumPy arrays and a standalone source extractor. It uses axis-wise mean/std/RMS features, with no trained encoder.

## Sources

| Dataset | Original source | Encoder |
| --- | --- | --- |
| CIFAR-100 | [University of Toronto dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) | [DINOv2 small](https://huggingface.co/facebook/dinov2-small) |
| ESC-50 | [Official ESC-50 repository](https://github.com/karolpiczak/ESC-50) | [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) |
| Twenty Newsgroups | [scikit-learn dataset documentation](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

Install feature-extraction dependencies with `python -m pip install -e ".[features]"`. Install mutually compatible PyTorch, TorchVision and TorchAudio builds for the intended CPU or CUDA runtime. The learning experiments themselves use CPU NumPy, not the encoder runtime.

```sh
python -m delayed_readouts acquire --dataset cifar100_dinov2 --raw-root data/raw
python -m delayed_readouts acquire --dataset esc50_ast --raw-root data/raw
python -m delayed_readouts acquire --dataset twenty_newsgroups_minilm --raw-root data/raw
```

Each acquisition command performs network access. No dataset is fetched at import or during `plan`, `run`, `summarize` or the synthetic tests. Raw data remain in the selected local directory.

## Encoders

Supply a local encoder snapshot explicitly. The `model` command accepts an upstream version chosen by the reproducer and downloads only model/configuration/tokenizer files. It rejects moving `main` and `master` defaults. Model version identifiers are not bundled integrity catalogues. Record the model version with the experiment outside the source repository when strict version comparison is required.

```sh
python -m delayed_readouts model --dataset twenty_newsgroups_minilm --revision YOUR_MODEL_VERSION --output models/minilm
python -m delayed_readouts features --dataset twenty_newsgroups_minilm --raw-root data/raw --model-dir models/minilm --output data/features/twenty_newsgroups_minilm.npz --device cpu --batch-size 16
```

Equivalent commands apply to the image and audio domains with their corresponding local model directories. Extraction loads local files only. CUDA is opt-in with `--device cuda`; `--batch-size` is explicit. The image/text test splits are not encoded unless `--include-test` is supplied, and the experiment loader never reads test arrays. Audio fold5 remains opaque: only its CSV recording identities are used for overlap reporting, and `--include-test` is rejected for audio before loading an encoder or reading a waveform.

## Transformations

- Images: official CIFAR-100 training rows are stratified 80/20 with split seed `20260722`. Images are converted by the encoder's own processor, pooled and L2-normalized. Official training IDs are retained. Raw duplicates and label conflicts are not silently removed.
- Audio: official CSV order and original filenames/source-recording groups are retained. Folds 1-3, 4 and 5 define training, validation and optional test data. Waveforms are decoded, resampled to 16 kHz, passed through AST's declared pooled output and L2-normalized. A recording group shared by training and validation causes failure. Metadata overlaps involving the optional test fold are disclosed in the extraction metadata, even when no test waveform is read. In particular, validation and test recording groups must not be assumed disjoint. This acquisition capability is a new representation route; it does not reconstruct or replace the historical regenerated-filename mirror or its incomplete source correspondence.
- Text: headers, footers and quotes are removed by `fetch_20newsgroups`. The official training documents are stratified 80/20 with split seed `20260722`. MiniLM uses masked mean pooling, a 256-token limit and L2 normalization. Processed blank documents are retained and identified in the membership CSV.

Extraction writes a numeric NPZ bundle, a sample-membership CSV and software/device/batch metadata. The JSON records `batch_size` as the batch actually passed to the encoder and `requested_batch_size` as the command-line value; the audio encoder uses one quarter of the requested batch, with a minimum of one. Historical extraction device, batching, row chronology and complete audio correspondences are unavailable; a new extraction is not certified as the historical representation.

The historical audio correspondence tables retain 1,498 supported conditional row assignments and 102 unresolved rows out of 1,600. Conditional assignments do not certify every source waveform, encoder identity or cross-split independence. A new official-source extraction cannot retroactively resolve that historical uncertainty.

## Existing Features

A supplied bundle must contain `X_train`, `y_train`, `X_val`, `y_val`. Features are finite `float32` matrices; labels are `int64`, zero-based and complete for the declared class vocabulary. Shapes and population sizes must match the selected configuration. Extra test arrays are neither decoded nor used. Pickled object arrays are not accepted.
