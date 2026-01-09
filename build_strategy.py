import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
import scipy.optimize as opt
from pathlib import Path
import os
import polars as pl


ROOT = Path(r"/kaggle/working/")


df = pd.read_csv(r"/kaggle/input/hull-tactical-market-prediction/train.csv")
df = df.ffill().bfill().fillna(0)


drop_cols = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
feature_columns = [col for col in df.columns if col not in drop_cols]
feature_columns = [col for col in feature_columns if df[col].dtype in ['float64', 'int64']]

feature_variances = df[feature_columns].var()
constant_features = feature_variances[feature_variances == 0].index.tolist()
feature_columns = [col for col in feature_columns if col not in constant_features]

X = df[feature_columns]
y = df['market_forward_excess_returns']


split_idx = int(len(df) * 0.8)
X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
val_data = df.iloc[split_idx:].copy()


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

model = ElasticNet(
    alpha=0.0001,
    l1_ratio=0.5,
    random_state=42,
    max_iter=5000
)
model.fit(X_train_scaled, y_train)

val_predictions = model.predict(X_val_scaled)
val_data = val_data.copy()
val_data["pred_return_linear"] = val_predictions

tree_val = pd.read_csv(ROOT / "val_tree_pred.csv")


val_merged = val_data.merge(tree_val, on="date_id", how="inner")


alpha = 0.5
val_merged["pred_return_blend"] = (
    alpha * val_merged["pred_return_linear"]
    + (1 - alpha) * val_merged["pred_return_tree"]
)



def calculate_adjusted_sharpe_stable(weights, data):

    try:
        weights_array = np.array(weights, dtype=np.float64)


        strategy_returns = (
            data['risk_free_rate'].values * (1 - weights_array)
            + weights_array * data['forward_returns'].values
        )
        strategy_excess_returns = strategy_returns - data['risk_free_rate'].values
        market_excess_returns = data['forward_returns'].values - data['risk_free_rate'].values


        strategy_annual_return = np.mean(strategy_excess_returns) * 252
        market_annual_return = np.mean(market_excess_returns) * 252
        strategy_annual_vol = np.std(strategy_excess_returns) * np.sqrt(252)
        market_annual_vol = np.std(market_excess_returns) * np.sqrt(252)

        if strategy_annual_vol == 0 or market_annual_vol == 0:
            return 0.0

        raw_sharpe = strategy_annual_return / strategy_annual_vol


        vol_ratio = strategy_annual_vol / market_annual_vol
        excess_vol = max(0.0, vol_ratio - 1.2)
        vol_penalty = 1.0 + excess_vol

        return_gap = max(0.0, market_annual_return - strategy_annual_return)
        return_penalty = 1.0 + (return_gap ** 2) / 100.0

        adjusted_sharpe = raw_sharpe / (vol_penalty * return_penalty)

        if not np.isfinite(adjusted_sharpe) or abs(adjusted_sharpe) > 10:
            return 0.0

        return float(adjusted_sharpe)

    except Exception:
        return 0.0


def weight_mapping(predicted_return, sensitivity):
    base_weight = 1 + np.tanh(sensitivity * predicted_return)
    return np.clip(base_weight, 0, 2)


def objective_function(sensitivity):
    weights = [
        weight_mapping(pred, sensitivity)
        for pred in val_merged["pred_return_blend"].values
    ]
    score = calculate_adjusted_sharpe_stable(weights, val_merged)
    return -score


result = opt.minimize(
    objective_function,
    [1.0],
    method='Nelder-Mead',
    bounds=[(0.1, 20.0)],
    options={'maxiter': 200, 'xatol': 1e-6, 'fatol': 1e-6}
)

optimal_sensitivity = result.x[0]


test = pd.read_csv(r"/kaggle/input/hull-tactical-market-prediction/test.csv") 
#print(len(test))



test = test.ffill().bfill().fillna(0)
test = test[test["is_scored"] == True].copy()


X_test = test[feature_columns]            
X_test_scaled = scaler.transform(X_test)    
test_predictions = model.predict(X_test_scaled)


test["pred_return_linear"] = test_predictions

test_tree = pd.read_csv(ROOT / "test_tree_pred.csv")

test_merged = test.merge(test_tree, on="date_id", how="inner")


test_merged["pred_return_blend"] = (
    alpha * test_merged["pred_return_linear"]
    + (1 - alpha) * test_merged["pred_return_tree"]
)


test_merged["weight"] = [
    weight_mapping(pred, optimal_sensitivity)
    for pred in test_merged["pred_return_blend"].values
]

submission = test_merged[["date_id", "weight"]].sort_values("date_id")
#submission = submission.drop(columns=["date_id"])
submission = submission.rename(columns={"weight": "return_pred_test"})
submission = submission.set_index("date_id")


import kaggle_evaluation.default_inference_server


def predict(test: pl.DataFrame) -> pl.DataFrame:
    test_df = test.to_pandas().set_index("date_id")
    test_df = test_df.join(submission)
    test = test.with_columns(
        prediction = test_df["return_pred_test"].fillna(0.0).values
    )
    return test




inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway(("/kaggle/input/hull-tactical-market-prediction/",))
    
submission.to_parquet("submission.parquet", index=False)


