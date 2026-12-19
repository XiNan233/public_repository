# Source attribution and transformations

Barshan, B., and Altun, K. (2010). *Daily and Sports Activities* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5C59F.

The official source declares [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The licence text is retained in `LICENSE`. Source data and derived fixed-feature arrays are covered by those data terms; the software licence does not replace them.

The transformations are per-axis mean, population standard deviation and RMS over each source segment, concatenation into a 135-dimensional vector, and float32 storage. Labels follow the source activity directories; person and segment IDs are retained. Partitions use p1–p4, p5–p6 and p7–p8. Exact raw/feature contacts determine the stated development exclusions and confirmation eligibility mask. Original files, near-duplicate relationships and temporal dependence have not been otherwise corrected.

Official raw member names have the form `data/a01/p1/s01.txt`. These names are scientific source identifiers, independent of the computer where extraction takes place. The raw ZIP and model outputs are not included in this data package.
