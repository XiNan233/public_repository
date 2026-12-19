# Data and Model Sources

Derived training/validation feature arrays are included under `data/historical_features/` and sensor window arrays under `data/dsads/`, `data/hapt/`, and `data/wisdm_phone_gyroscope/`, with [dataset and encoder notices](data/historical_features/SOURCES_AND_LICENSES.md). Their original rights remain separate from the BSD-3-Clause code licence. Raw media and pretrained weights are acquired separately from their providers.

- DSADS: Billur Barshan and Kerem Altun (2010), [UCI Daily and Sports Activities](https://doi.org/10.24432/C5C59F), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [DSADS data notes](docs/DSADS.md).
- HAPT: Jorge Reyes-Ortiz, Davide Anguita, Luca Oneto and Xavier Parra (2015), [UCI Smartphone-Based Recognition of Human Activities and Postural Transitions](https://doi.org/10.24432/C54G7M), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- WISDM: Gary Weiss (2019), [UCI WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [WISDM data notes](data/wisdm_phone_gyroscope/README.md).
- CIFAR-100: Alex Krizhevsky, Vinod Nair and Geoffrey Hinton; [dataset and citation instructions](https://www.cs.toronto.edu/~kriz/cifar.html).
- ESC-50: Karol J. Piczak; [official source, clip attributions and data terms](https://github.com/karolpiczak/ESC-50). The full collection has noncommercial terms; the ESC-10 subset has distinct terms. This code uses the full ESC-50 configuration and does not alter those terms.
- Twenty Newsgroups: Jason Rennie's [original collection](https://qwone.com/~jason/20Newsgroups/), the [scikit-learn source description](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) and Nelson Liu's [by-date archive deposit](https://doi.org/10.6084/m9.figshare.3829962), which lists CC BY 4.0 for the deposit.
- DINOv2: [model card and upstream links](https://huggingface.co/facebook/dinov2-small).
- Audio Spectrogram Transformer: [model card and upstream links](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).
- MiniLM sentence embeddings: [model card and upstream links](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

NumPy, SciPy, scikit-learn, PyTorch, TorchVision, TorchAudio, Transformers and Matplotlib retain their own licenses and attribution requirements. Consult the installed distributions and source pages. The distributed sensor windows and derived feature arrays retain their source-specific terms. Raw source archives and pretrained weights are available from their providers.
