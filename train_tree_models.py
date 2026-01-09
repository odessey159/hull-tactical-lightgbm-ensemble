import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from pathlib import Path   # ★ 新增

ROOT = Path(r"/kaggle/working/")

train=pd.read_csv("/kaggle/input/hull-tactical-market-prediction/train.csv")
test=pd.read_csv("/kaggle/input/hull-tactical-market-prediction/test.csv")
#train=pd.read_csv("D:\\download/train.csv")
#test=pd.read_csv("D:\\download/test.csv")


train["lagged_forward_returns"]=train["forward_returns"].shift(1)
train["lagged_risk_free_rate"]=train["risk_free_rate"].shift(1)
train["lagged_market_forward_excess_returns"]=train["market_forward_excess_returns"].shift(1)
train_row_na_ratio=train.isna().mean(axis=1)
train_clean=train[train_row_na_ratio<0.7].reset_index(drop=True)




y=train_clean["forward_returns"]
dropcol=["risk_free_rate","market_forward_excess_returns","forward_returns"]
x=train_clean.drop(columns=dropcol)

split_index=int(len(train_clean)*0.8)
x_train=x.iloc[:split_index]
y_train=y.iloc[:split_index]

x_val=x.iloc[split_index:]
y_val=y.iloc[split_index:]


model1=LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
)

model2=LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=3.0
)

model3=LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.01,
    subsample=0.6,
    colsample_bytree=0.6,
    reg_lambda=10.0
)

model1.fit(x_train,y_train)
model2.fit(x_train,y_train)
model3.fit(x_train,y_train)



x_test=test[x_train.columns]
return_pred_test=(0.1*model1.predict(x_test)+0.7*model2.predict(x_test)+0.2*model3.predict(x_test))

np.set_printoptions(suppress=True)
#print(model1.predict(x_test))
#print(model2.predict(x_test))
#print(model3.predict(x_test))

#print(return_pred_test)


y_pred_val = (
    0.1 * model1.predict(x_val)
    + 0.7 * model2.predict(x_val)
    + 0.2 * model3.predict(x_val)
)

# 验证集对应的 date_id（来自 train_clean 的后 20%）
val_ids = train_clean["date_id"].iloc[split_index:]

val_tree_pred = pd.DataFrame({
    "date_id": val_ids.values,
    "pred_return_tree": y_pred_val
})
val_tree_pred.to_csv(ROOT / "val_tree_pred.csv", index=False)   # ★

# 测试集预测也导出一份，后面做 Kaggle 提交用
test_tree_pred = pd.DataFrame({
    "date_id": test["date_id"],
    "pred_return_tree": return_pred_test
})
test_tree_pred.to_csv(ROOT / "test_tree_pred.csv", index=False) # ★
