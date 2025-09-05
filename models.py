import os
import glob
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, LeaveOneGroupOut
from sklearn.linear_model import MultiTaskElasticNet, MultiTaskElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import BaseEstimator, TransformerMixin


# Feature correlation filter
class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.keep_columns_ = None

    def fit(self, X, y=None):
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.threshold)]
        self.keep_columns_ = [c for c in df.columns if c not in to_drop]
        return self

    def transform(self, X):
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        return df.loc[:, [c for c in self.keep_columns_ if c in df.columns]]


# Add protocol stage features
def add_protocol_stages_features(features_df, rp_df, protocol_stages):
    features_df = features_df.copy()
    features_df.index = features_df.index.str.strip().str.upper()
    rp_df = rp_df.copy()
    rp_df['Electrode type'] = rp_df['Electrode type'].str.strip().str.upper()
    for stage in protocol_stages:
        stage_map = rp_df[rp_df['Protocol stage'] == stage].set_index('Electrode type')['Avg Dchg (mAh/g)']
        features_df[stage] = features_df.index.map(stage_map)
    return features_df.dropna(subset=protocol_stages)


# Split and reduce features
def split_and_reduce_features(df, protocol_stages, test_size=0.3, random_state=42, corr_threshold=0.55):
    df = df.copy()
    electrode_type = df.index.to_numpy()
    X = df.drop(columns=protocol_stages)
    y = df[protocol_stages]

    X_train, X_test, y_train, y_test, strat_train, strat_test = train_test_split(
        X, y, electrode_type,
        test_size=test_size,
        random_state=random_state,
        stratify=electrode_type
    )

    corr_filter = CorrelationFilter(threshold=corr_threshold).fit(X_train)
    keep_features = corr_filter.keep_columns_
    X_train_reduced = X_train[keep_features]
    X_test_reduced = X_test[keep_features]

    return X_train, X_test, y_train, y_test, X_train_reduced, X_test_reduced


# Multitask ElasticNet training
def multitask_elasticnet(X_train, y_train, X_test, y_test, seed=42):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import MultiTaskElasticNetCV, MultiTaskElasticNet
    from sklearn.metrics import r2_score, mean_squared_error
    import numpy as np
    import pandas as pd

    # CV splits
    cv_obj = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv_obj.split(X_train, X_train.index.to_numpy()))
    
    alphas = np.logspace(-4, 4, 20)
    l1_ratios = np.linspace(0.1, 0.9, 9)

    # scale features and targets
    X_tr, X_te = X_train.values, X_test.values
    y_tr, y_te = y_train.values, y_test.values
    xsc, ysc = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr)
    X_tr_s, X_te_s, y_tr_s = xsc.transform(X_tr), xsc.transform(X_te), ysc.transform(y_tr)

    # Fit Elastic Net with CV
    enet_cv = MultiTaskElasticNetCV(alphas=alphas, l1_ratio=l1_ratios,
                                    cv=splits, random_state=seed,
                                    max_iter=10000, n_jobs=-1).fit(X_tr_s, y_tr_s)
    a, l1 = enet_cv.alpha_, enet_cv.l1_ratio_

    # Track CV performance per fold
    r2s_per_target = {t: [] for t in y_train.columns}
    splits_results = []

    for fold, (ti, vi) in enumerate(splits):
        m = MultiTaskElasticNet(alpha=a, l1_ratio=l1, random_state=seed, max_iter=10000)
        m.fit(X_tr_s[ti], y_tr_s[ti])
        y_val_pred = m.predict(X_tr_s[vi])
        y_val_true = y_tr_s[vi]
        for i, tgt in enumerate(y_train.columns):
            r2 = r2_score(y_val_true[:, i], y_val_pred[:, i])
            r2s_per_target[tgt].append(r2)
            splits_results.append({"Target": tgt, "Fold": fold, "Val R²": r2})

    # Fit final model on all training data
    final = MultiTaskElasticNet(alpha=a, l1_ratio=l1, random_state=seed, max_iter=10000)
    final.fit(X_tr_s, y_tr_s)
    y_pred = ysc.inverse_transform(final.predict(X_te_s))

    # Determine features with nonzero coefficients
    coef_mask = (final.coef_ != 0).any(axis=0)
    final_features = X_train.columns[coef_mask].tolist()
    num_features = len(final_features)

    # Build results per target
    results, preds = [], []
    for i, tgt in enumerate(y_train.columns):
        test_r2 = r2_score(y_test[tgt], y_pred[:, i])
        results.append({
            "Target": tgt,
            "Model": "MultiTaskElasticNet",
            "Alpha": a,
            "L1_ratio": l1,
            "Train CV R² (mean)": np.mean(r2s_per_target[tgt]),
            "Train CV R² (std)": np.std(r2s_per_target[tgt]),
            "Test R²": test_r2,
            "Num Features": num_features,
            "Features": final_features
        })
        preds.append(pd.DataFrame({
            "Target": tgt,
            "Actual": y_test[tgt],
            "Predicted": y_pred[:, i],
            "Model": "MultiTaskElasticNet"
        }))

    # Overall test metrics
    y_test_flat = y_test.values.flatten()
    y_pred_flat = y_pred.flatten()
    overall_metrics_df = pd.DataFrame([{
        "Model": "MultiTaskElasticNet",
        "Alpha": a,
        "L1_ratio": l1,
        "Num Features": num_features,
        "Features": final_features,
        "Overall Test R²": r2_score(y_test_flat, y_pred_flat),
        "Overall Test RMSE": np.sqrt(mean_squared_error(y_test_flat, y_pred_flat)),
        "Overall Mean % Error": np.nanmean(
            np.abs(y_test_flat - y_pred_flat) / np.where(y_test_flat != 0, np.abs(y_test_flat), np.nan) * 100
        )
    }])

    return pd.DataFrame(results), pd.DataFrame(splits_results), pd.concat(preds, ignore_index=True), overall_metrics_df



# LOFO evaluation function
def multitask_elasticnet_lofo(df, protocol_stages, corr_threshold=0.5, seed=42, final_test_forms=None):
    rng = random.Random(seed)
    groups = df.index.to_series().astype(str)

    if final_test_forms is not None:
        final_test_mask = groups.isin(final_test_forms)
        train_val_mask = ~final_test_mask
        X_final_test = df.loc[final_test_mask].drop(columns=protocol_stages)
        y_final_test = df.loc[final_test_mask][protocol_stages]
        X_train_val = df.loc[train_val_mask].drop(columns=protocol_stages)
        y_train_val = df.loc[train_val_mask][protocol_stages]
        groups_train_val = groups[train_val_mask]
    else:
        X_train_val = df.drop(columns=protocol_stages)
        y_train_val = df[protocol_stages]
        groups_train_val = groups
        X_final_test, y_final_test = None, None

    logo = LeaveOneGroupOut()
    test_records, preds_records = [], []

    for train_idx, test_idx in logo.split(X_train_val, y_train_val, groups_train_val):
        test_form = groups_train_val.iloc[test_idx].unique()[0]
        X_train, X_test = X_train_val.iloc[train_idx], X_train_val.iloc[test_idx]
        y_train, y_test = y_train_val.iloc[train_idx], y_train_val.iloc[test_idx]

        corr_filter = CorrelationFilter(threshold=corr_threshold).fit(X_train)
        X_train_red = corr_filter.transform(X_train)
        X_test_red = X_test.reindex(columns=X_train_red.columns, fill_value=0)

        xsc, ysc = StandardScaler().fit(X_train_red), StandardScaler().fit(y_train)
        X_train_s, X_test_s, y_train_s = xsc.transform(X_train_red), xsc.transform(X_test_red), ysc.transform(y_train)

        enet_cv = MultiTaskElasticNetCV(
            alphas=np.logspace(-3, 1, 10),
            l1_ratio=[0.05, 0.1, 0.3, 0.5, 0.7],
            cv=min(5, max(2, len(np.unique(X_train_red.index)))),
            max_iter=10000,
            n_jobs=-1,
            random_state=seed
        ).fit(X_train_s, y_train_s)
        best_alpha, best_l1 = float(enet_cv.alpha_), float(enet_cv.l1_ratio_)

        final_model = MultiTaskElasticNet(alpha=best_alpha, l1_ratio=best_l1, max_iter=10000, random_state=seed)
        final_model.fit(X_train_s, y_train_s)
        y_test_pred = ysc.inverse_transform(final_model.predict(X_test_s))

        test_r2 = r2_score(y_test.values.flatten(), y_test_pred.flatten())
        test_rmse = np.sqrt(mean_squared_error(y_test.values.flatten(), y_test_pred.flatten()))
        test_mae = mean_absolute_error(y_test.values.flatten(), y_test_pred.flatten())

        test_records.append({
            "Held-out formulation": test_form,
            "Model": "MultiTaskElasticNet",
            "Test R²": test_r2,
            "Test RMSE": test_rmse,
            "Test MAE": test_mae,
            "Alpha": best_alpha,
            "L1_ratio": best_l1,
            "Num Features": X_train_red.shape[1],
            "Features": list(X_train_red.columns)
        })
        preds_records.append(pd.DataFrame({
            "Held-out formulation": test_form,
            "Actual": y_test.values.flatten(),
            "Predicted": y_test_pred.flatten(),
            "Model": "MultiTaskElasticNet"
        }))

    # Combine test predictions
    all_test_preds_df = pd.concat(preds_records, ignore_index=True)
    per_formulation_test_df = pd.DataFrame(test_records)

    # Create empty DataFrames for outputs not yet implemented
    per_formulation_train_df = pd.DataFrame()
    selection_freq_df = pd.DataFrame()
    per_formulation_per_rate_df = pd.DataFrame()
    final_test_metrics_df = pd.DataFrame()
    final_test_preds_df = X_final_test if X_final_test is not None else pd.DataFrame()

    return (
        per_formulation_train_df,
        per_formulation_test_df,
        all_test_preds_df,
        selection_freq_df,
        per_formulation_per_rate_df,
        final_test_metrics_df,
        final_test_preds_df
    )

def save_dfs(dfs_dict, filename="results.xlsx"):

    with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
        for name, df in dfs_dict.items():
            df.to_excel(writer, sheet_name=name)
    print(f"All DataFrames saved to {filename}")