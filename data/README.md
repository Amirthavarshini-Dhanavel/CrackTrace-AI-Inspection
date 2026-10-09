# data/

Not committed, except this file and `splits/`.

```text
data/
├── public/                                       # downloaded datasets — see docs/DATASETS.md
│   ├── Ozgenel Segmentation/{rgb,BW}/            # extracted from concreteCrackSegmentationDataset.rar
│   ├── SDNET2018/{D,P,W}/{C*,U*}/
│   ├── Masonry crack set/{Positive,Negative}/
│   └── Concrete Crack Images for Classification/{Positive,Negative}/
├── own/                                          # your photos + ground_truth.csv
└── splits/                                       # fixed split lists (committed)
```

Regenerate the split lists with `python training/make_splits.py`.

`own/ground_truth.csv` columns:

```text
file, site, crack_id, distance_cm, surface, true_max_width_mm, true_length_mm, notes
```
