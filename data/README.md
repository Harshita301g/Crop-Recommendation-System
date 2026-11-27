# Dataset: Crop Recommendation

Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

2,200 rows, 22 crops (100 rows each). Columns:
`N, P, K, temperature, humidity, ph, rainfall, label`

**Download (browser):** open the link above, click **Download**, extract the zip,
and put `Crop_recommendation.csv` in this `data` folder.

**Or with the Kaggle CLI:**
```bash
kaggle datasets download -d atharvaingle/crop-recommendation-dataset -p data --unzip
```

The project finds the CSV automatically as long as it is somewhere inside `data/`.
