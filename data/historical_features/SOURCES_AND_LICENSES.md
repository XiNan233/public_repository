# Sources and licence information

The arrays are historical research features derived from the sources below. The upstream datasets and models retain their respective rights; no blanket BSD or other replacement licence is applied to this directory.

| Data | Source and attribution | Upstream licence information |
| --- | --- | --- |
| CIFAR-100 | Alex Krizhevsky, Vinod Nair and Geoffrey Hinton; [original dataset page](https://www.cs.toronto.edu/~kriz/cifar.html); [historical acquisition mirror](https://huggingface.co/datasets/uoft-cs/cifar100) | The original page requests citation of Krizhevsky's 2009 technical report and does not specify an explicit data licence. The mirror's dataset card identifies the licence as `unknown`. No new data licence is inferred here. |
| ESC-50 | Karol J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015; [official source](https://github.com/karolpiczak/ESC-50); [historical acquisition mirror](https://huggingface.co/datasets/quinnlue/esc50/tree/ea5257d8ec03aace5cd22fb5493980666b55bede) | The official source specifies Creative Commons Attribution–NonCommercial 3.0 for ESC-50 and separately identifies ESC-10 as CC BY. Its per-clip licence and attribution document is retained in `third_party/esc50_upstream_license_and_attributions.txt`. The conditional historical row correspondence is supplied separately. |
| Twenty Newsgroups | Jason Rennie's [original collection](https://qwone.com/~jason/20Newsgroups/); Nelson Liu's [scikit-learn by-date archive deposit, version 2](https://doi.org/10.6084/m9.figshare.3829962); [scikit-learn loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_twenty_newsgroups.py) | The Figshare deposit for the by-date archive used by the loader lists CC BY 4.0. That entry documents the terms stated by the depositor. Rights in individual original messages remain with their holders. The historical inputs split the by-date training texts into fitting and validation populations, preprocess the text and encode it with MiniLM. |

The recorded feature-extraction models are:

| Model | Recorded revision | Declared model licence |
| --- | --- | --- |
| [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | Apache-2.0, as declared in the [revision-specific model card](https://huggingface.co/facebook/dinov2-small/blob/ed25f3a31f01632728cabb09d1542f84ab7b0056/README.md) |
| [MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | `f826b80d28226b62986cc218e5cec390b1096902` | BSD-3-Clause, as declared on the model page |
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0, as declared in the [revision-specific model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) |

Model identifiers and revisions are taken from the historical feature metadata. They document the recorded encoder selection; the feature files remain the direct inputs for replay. Extraction device, batching and complete row chronology are not fully documented. No model weights are distributed in this directory.

The licence-source check used the upstream dataset pages, the ESC-50 attribution file and the Figshare record of the scikit-learn by-date archive.
