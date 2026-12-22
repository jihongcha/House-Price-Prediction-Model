# Dataset

The existing competition files have been relocated here without altering their contents.

- `train.csv`: 1,460 labeled observations; 81 columns including `Id` and `SalePrice`.
- `test.csv`: 1,459 unlabeled observations; 80 columns including `Id`.
- `sample_submission.csv`: 1,459 test IDs and the competition's example predictions. The maintained pipeline does not train on these predictions.
- `data_description.txt`: competition variable descriptions.

Source: [Kaggle — House Prices: Advanced Regression Techniques, data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). Kaggle's data page identifies the dataset license as MIT; review and comply with the competition rules and any applicable upstream terms when downloading or reusing the files.

Original data attribution: De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). [https://doi.org/10.1080/10691898.2011.11889627](https://doi.org/10.1080/10691898.2011.11889627).

The prior repository audit confirmed unique and disjoint train/test IDs, matching predictor columns, all positive labeled sale prices, and no mismatched data rows. No new external data or test labels are used. Data checksums are saved in each maintained run report.
