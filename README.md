# 🌾 Crop Recommendation System

Machine learning project. Given soil nutrients (N, P, K), temperature, humidity,
pH and rainfall, the model recommends the most suitable crop out of 22.

## Features
- Compares 5 models with 5-fold cross-validation (Logistic Regression, KNN,
  Decision Tree, Random Forest, Gradient Boosting) and keeps the best one
- Held-out test evaluation: accuracy, per-crop precision/recall/F1, confusion matrix
- Feature-importance chart (which inputs matter most)
- Command-line prediction and a **Streamlit web app** with sliders

## Project structure
```
crop-recommendation/
├── app/streamlit_app.py     # web app
├── data/README.md           # how to get the dataset
├── models/                  # trained model (created by training)
├── results/                 # charts and reports (created by training)
├── src/
│   ├── config.py            # paths, features, slider ranges
│   ├── data.py              # load CSV + train/test split
│   ├── train.py             # compare models, evaluate, save
│   ├── evaluate.py          # re-evaluate the saved model
│   └── predict.py           # command-line recommendation
├── requirements.txt
└── LICENSE
```

## Setup
```bash
git clone https://github.com/Harshita301g/crop-recommendation.git
cd crop-recommendation
python -m venv .venv
.venv\Scripts\activate           # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
[Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset):
2,200 rows, 22 crops. Put `Crop_recommendation.csv` in `data/` - see [data/README.md](data/README.md).

## Usage
```bash
python -m src.train          # compare models, evaluate, save model + charts (about 1 minute)
python -m src.evaluate       # re-check accuracy on the test set
python -m src.predict --N 90 --P 42 --K 43 --temperature 21 --humidity 82 --ph 6.5 --rainfall 203
streamlit run app/streamlit_app.py
```

## Method
1. **Split:** 80% train / 20% test, stratified so every crop appears in both.
2. **Model selection:** 5-fold cross-validation on the training data only.
3. **Final test:** the best model is evaluated once on the untouched test set.
4. **Explainability:** permutation importance shows which inputs drive predictions.

## Results
Cross-validation on the training set (1,760 rows):

| Model | 5-fold CV accuracy |
|-------|--------------------|
| **Random Forest** | **99.43%** |
| Gradient Boosting | 99.20% |
| Decision Tree | 98.52% |
| Logistic Regression | 96.82% |
| KNN | 96.53% |

The best model (Random Forest) was then evaluated once on a held-out test set of
440 rows that was never used for training or model selection:

| Metric | Value |
|--------|-------|
| Best model | Random Forest |
| Test accuracy | 99.55% |
| Macro precision / recall / F1 | 99.57% / 99.55% / 99.55% |

Only 2 of 440 test samples were misclassified. Charts are saved in `results/`:
model comparison, confusion matrix, feature importance.

## Limitations
- This public dataset is very clean and well separated, so accuracy is usually
  near 99%. Real farms have noisier data, so real-world performance would be lower.
- The model does not know about local farming practice, market prices, seasons or
  crop rotation. It is a decision aid, not a replacement for an agronomist.
- Only 22 crops are supported and every crop has exactly 100 examples.

## License
MIT