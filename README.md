Hull Tactical Market Prediction

A two-stage solution for the Kaggle Hull Tactical – Market Prediction competition.
The goal is to predict daily market exposure weights for the S&P 500 under a volatility-adjusted Sharpe ratio metric.

Pipeline Overview

Train tree-based models (LightGBM) and generate return predictions

Blend tree and linear model predictions

Optimize portfolio weights and generate a Kaggle submission

Files

train_tree_models.py
Trains multiple LightGBM models on historical data and exports predicted forward returns for both the validation set and the test set.

build_strategy.py
Trains a linear (ElasticNet) model, blends linear and tree predictions, optimizes the weight-mapping sensitivity parameter on a validation split, and generates the final submission.

test.py
Converts the generated Parquet submission file into CSV format for manual upload or inspection.

train.csv
Training dataset provided by the competition (not included in this repository).

test.csv
Test dataset provided by the competition (not included in this repository).

submission.parquet
Generated submission file produced by build_strategy.py.

submission.csv
Final CSV submission converted from the Parquet file.

notebook.ipynb
Exploratory notebook used during development (optional, not required to run the pipeline).

report.pdf
Technical report describing the modeling and optimization approach (optional).

How to Run
pip install numpy pandas scikit-learn lightgbm scipy polars pyarrow
python train_tree_models.py
python build_strategy.py
python test.py

Notes

Data files are not included. Download them from the Kaggle competition page.

The public leaderboard score is not meaningful, as the public test set mirrors recent training data.

The focus of this project is stability and risk-adjusted performance rather than short-term return accuracy.
