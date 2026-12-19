# HAPT sensor features

Source data are from Reyes-Ortiz, Anguita, Oneto and Parra, *Smartphone-Based Recognition of Human Activities and Postural Transitions*. UCI Machine Learning Repository, 2015. [DOI and source archive](https://doi.org/10.24432/C54G7M). The source is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The arrays here derive from that source and carry the same attribution and terms.

Compared with the source, these inputs use the six basic activities only. Each feature row summarizes one nonoverlapping 100-sample window inside a labelled interval. The transformation keeps windows in the common interior of possible zero- and one-based inclusive endpoint conventions and removes blocks with ambiguous overlap. The eighteen features comprise axis means, population standard deviations and root mean squares, calculated in double precision and then cast to FP32. Each statistic lists the three accelerometer axes followed by the three gyroscope axes. Labels are zero-based activity codes.

| Role | People | Windows |
|---|---:|---:|
| Fitting and stream feedback | 10 | 2,378 |
| Development | 5 | 1,213 |
| Confirmation | 15 | 3,473 |

The roles use disjoint participant memberships. Each row in `membership.csv` records its public source experiment and sample coordinates. The exact raw-block and exact feature checks identified no contacts in either sensor modality among the admitted candidates. Confirmation compared against the earlier fitting and development candidates before scoring. The two modalities share the same windows and person identifiers.

Each role provides three aligned arrays, `features.npy`, `labels.npy` and `subject_ids.npy`. The repo supplies derived features and source memberships. Raw sensor streams remain available from UCI.
