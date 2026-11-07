### Dataset statistics: images and pixel share (%) of each defect class per split

| Dataset | Split | Images | Pixel share of defect classes (%) | Images containing the class |
|---|---|---|---|---|
| UCF-EL official (ours) | train | 8587 | crack 5.469; contact 2.072; interconnect 0.086; corrosion 0.055 | crack 3366; contact 7250; interconnect 168; corrosion 49 |
| UCF-EL official (ours) | val | 975 | crack 3.946; contact 1.039; interconnect 0.110; corrosion 0.010 | crack 422; contact 802; interconnect 35; corrosion 6 |
| UCF-EL official (ours) | test | 2289 | crack 5.613; contact 2.136; interconnect 0.110; corrosion 0.047 | crack 918; contact 1984; interconnect 44; corrosion 12 |
| UCF-EL, PV-S3 lists ∩ UCF masks | train | 8931 | – | crack 3554; contact 7708; interconnect 201; corrosion 51 |
| UCF-EL, PV-S3 lists ∩ UCF masks | val | 2202 | – | crack 886; contact 1893; interconnect 46; corrosion 15 |
| CSB dataset_20221008 | train | 2212 | crack 0.209; gridline 0.561; inactive 0.182 | crack 960; gridline 1328; inactive 224 |
| CSB dataset_20221008 | val | 70 | crack 0.315; gridline 0.574; inactive 0.250 | crack 29; gridline 44; inactive 8 |
| CSB dataset_20221008 | test | 72 | crack 0.383; gridline 0.638; inactive 0.371 | crack 38; gridline 44; inactive 9 |

UCF-EL val is a module-disjoint 10 % hold-out of the official training split; the official test split is used only for the single evaluation per phase. CSB train includes the dataset's own flip / mirror / rotate copies (553 originals).
