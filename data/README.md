# Dataset

The dataset is **not included** in this repository. Please download it from its original source:

**Dengue-Climate Dataset of Bangladesh (2008–2022)** by samiulbari, Kaggle
<https://www.kaggle.com/datasets/samiulbari/dengue-dataset-of-bangladesh>

## Download

1. Sign in to Kaggle and open the link above.
2. Click **Download** and unzip the file.
3. For Google Colab: create a folder named `dataset` in your Google Drive (`My Drive/dataset/`) and put the file there. The notebook finds any `.csv`, `.xlsx` or `.xls` file in that folder.

Alternatively, with the Kaggle CLI configured:

```bash
kaggle datasets download -d samiulbari/dengue-dataset-of-bangladesh --unzip -p data/
```

## Expected contents

180 monthly rows from January 2008 to December 2022 with these columns (exact names may differ; the notebook matches them by keyword):

| Column | Meaning |
|---|---|
| YEAR, MONTH | Date of the record |
| MIN_TEMP | Minimum temperature (°C) |
| MAX_TEMP | Maximum temperature (°C) |
| HUMIDITY | Humidity (%) |
| RAINFALL | Rainfall (mm) |
| DENGUE_CASES | Reported dengue cases in Bangladesh that month |

Please follow the license and terms shown on the Kaggle page when using the data.
