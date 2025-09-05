import pandas as pd
from tqdm import tqdm
from models import (
    add_protocol_stages_features,
    split_and_reduce_features,
    multitask_elasticnet,
    multitask_elasticnet_lofo,
    save_dfs
)

df_features = pd.read_excel("feature_extraction.xlsx", index_col=0)
df_rp = pd.read_excel("rp.xlsx")

protocol_stages = df_rp['Protocol stage'].unique()
df_features = add_protocol_stages_features(df_features, df_rp, protocol_stages)

X_train, X_test, y_train, y_test, X_train_red, X_test_red = split_and_reduce_features(df_features, protocol_stages)

print("Running Multitask ElasticNet")
results, splits_results, preds, overall_metrics = multitask_elasticnet(
    X_train_red, y_train, X_test_red, y_test
)

print("Running LOFO evaluation")
# Wrap LOFO with tqdm to watch progress per held-out formulation
lofo_train, lofo_test, lofo_preds, lofo_feat_freq, lofo_rate, lofo_metrics, lofo_final_preds = multitask_elasticnet_lofo(
    df_features, protocol_stages
)

dfs_to_save = {
    "MTE_Results": results,
    "MTE_Folds": splits_results,
    "MTE_TestPreds": preds,
    "MTE_TestOverall": overall_metrics,
    "LOFO_TrainResults": lofo_train,
    "LOFO_CVTestResults": lofo_test,
    "LOFO_CVTestPreds": lofo_preds,
    "LOFO_FeatureFreq": lofo_feat_freq,
    "LOFO_RateResults": lofo_rate,
    "LOFO_TestMetrics": lofo_metrics,
    "LOFO_TestPreds": lofo_final_preds
}

save_dfs(dfs_to_save, filename="models_results.xlsx")
print("All results saved to models_results.xlsx")
