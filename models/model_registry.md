# Refund Risk Model Registry

## Model v1 — Baseline

- Filename: model_v1.pkl
- Training file: src/train.py
- Model type: Logistic Regression L2
- Date: 2026-12-20
- Threshold: 0.5
- Test ROC-AUC: 0.6226
- Test F1: 0.2347

### Hyperparameters

```text
{'C': 1.0, 'class_weight': 'balanced', 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 1000, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': 42, 'solver': 'liblinear', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
```

## Model v2 — Champion

- Filename: model_v2.pkl
- Training file: src/train.py
- Model type: Random Forest
- Date: 2026-12-20
- Threshold: 0.4
- Test ROC-AUC: 0.6267
- Test F1: 0.2209

### Hyperparameters

```text
{'bootstrap': True, 'ccp_alpha': 0.0, 'class_weight': 'balanced', 'criterion': 'gini', 'max_depth': 5, 'max_features': 'sqrt', 'max_leaf_nodes': None, 'max_samples': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 5, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'n_estimators': 200, 'n_jobs': 2, 'oob_score': True, 'random_state': 42, 'verbose': 0, 'warm_start': False}
```