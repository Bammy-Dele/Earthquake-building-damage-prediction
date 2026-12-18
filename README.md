# Predicting Earthquake Building Damage Using ANNs

COM4573 Artificial Neural Networks: course project (progress version, Week 11).

## Contents
- `earthquake_damage_ann.ipynb`: the full experiment, already executed, with outputs
- `earthquake_damage_ann.py`: the same code as a plain script (percent-format cells)
- `figures/`: EDA, RF feature importance, learning curves, confusion matrices, model comparison
- `results/`: `results.csv` / `results.json` (all metrics), error rate by region

## Data
Download `train_values.csv` and `train_labels.csv` from the DrivenData competition
"Richter's Predictor: Modeling Earthquake Damage"
(https://www.drivendata.org/competitions/57/nepal-earthquake/) and put them in `./data/`.
Only the labelled training file is used. It is split 70/15/15 (stratified, seed 42).

## Run
```
pip install -r requirements.txt
jupyter notebook earthquake_damage_ann.ipynb      # or: python earthquake_damage_ann.py
```
The whole run takes about 3 minutes on a laptop CPU. No GPU is needed.

## Models
| Model | Input | Notes |
|---|---|---|
| Logistic Regression | sparse one-hot | multinomial, lbfgs |
| Random Forest | dense + integer geo IDs | 200 trees |
| ANN-1 | sparse one-hot (12,728 features) | 128-64 MLP |
| ANN-2 | dense features + geo embeddings (4/16/32-d) | 256-128-64 MLP, BatchNorm, Dropout 0.3 |
| ANN-2 (class-weighted) | same as ANN-2 | inverse-frequency class weights |
