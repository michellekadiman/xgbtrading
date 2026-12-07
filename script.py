import itertools
import pandas as pd
import numpy as np
import xgboost as xgb
class Strategy():
    def __init__(self):
        pass

    def train_data(self,
                   train_x,
                   train_y,
                   valid_x,
                   valid_y,
                   n_estimators,
                   learning_rate,
                   max_depth,
                   subsample,
                   colsample_bytree,
                   ):
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            tree_method="hist",
            eval_metric="rmse",
            random_state=42,
        )

        model.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], verbose=False)

        return model

    def validate_model(self,
                       model,
                       valid_x,
                       valid_y,
                       ):
        pred_y = model.predict(valid_x)

        return float(np.sqrt(np.mean((np.asarray(valid_y) - pred_y) ** 2)))

    def pm_tune(self,
                train_x,
                train_y,
                valid_x,
                valid_y,
                param_grid,
                ):
        keys = list(param_grid.keys())
        records = []
        models = []

        for values in itertools.product(*param_grid.values()):
            params = dict(zip(keys, values))
            model = self.train_data(train_x, train_y, valid_x, valid_y, **params)
            rmse = self.validate_model(model, valid_x, valid_y)
            records.append({**params, "rmse": rmse})
            models.append(model)

        tune_result = pd.DataFrame(records)
        best_idx = tune_result["rmse"].idxmin()
        best_params = tune_result.loc[best_idx, keys].to_dict()
        best_params["n_estimators"] = int(best_params["n_estimators"])
        best_params["max_depth"] = int(best_params["max_depth"])

        return best_params, tune_result, models

    def pm_performace(self,
                      daily_ret,
                      annual_days=252,
                      ):
        daily_ret = np.asarray(daily_ret, dtype=float)

        def cal_max_drawdown(nav):
            peak = np.maximum.accumulate(nav)
            return np.min(nav / peak - 1)

        nav = np.cumprod(1 + daily_ret)
        total_ret = nav[-1] - 1
        annual_ret = nav[-1] ** (annual_days / len(daily_ret)) - 1
        annual_vol = np.std(daily_ret, ddof=1) * np.sqrt(annual_days)
        sharpe = np.mean(daily_ret) / np.std(daily_ret, ddof=1) * np.sqrt(annual_days)
        max_drawdown = cal_max_drawdown(nav)
        win_rate = np.mean(daily_ret[daily_ret != 0] > 0)

        performance = pd.Series({
            "total_ret": total_ret,
            "annual_ret": annual_ret,
            "annual_vol": annual_vol,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
        })

        return performance

    def backtest(self,
                 model,
                 test_x,
                 test_y,
                 ):

        # predicted next-day return > 0 -> invest (1); otherwise stay in cash (0)
        pred_y = model.predict(test_x)
        position = (pred_y > 0).astype(float)
        daily_ret = (np.exp(np.asarray(test_y)) - 1) * position

        return daily_ret