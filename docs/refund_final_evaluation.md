# Optimised Refund Risk Evaluation

Model: Random Forest
Decision threshold: 0.25
Test records: 800

## Performance comparison

| Metric | Original | Optimised |
|---|---:|---:|
| accuracy | 0.8900 | 0.6963 |
| precision | 0.4000 | 0.1962 |
| recall | 0.0706 | 0.6000 |
| f1 | 0.1200 | 0.2957 |
| roc_auc | 0.6610 | 0.6610 |
| average_precision | 0.2074 | 0.2074 |

## Confusion matrix

```text
[[506, 209], [34, 51]]
```

## Classification report

```text
              precision    recall  f1-score   support

           0       0.94      0.71      0.81       715
           1       0.20      0.60      0.30        85

    accuracy                           0.70       800
   macro avg       0.57      0.65      0.55       800
weighted avg       0.86      0.70      0.75       800

```

## Limitations

- Dataset is entirely synthetic.
- Threshold selected using training-set out-of-fold predictions.
- Test set was previously evaluated at the default threshold.
- Model scores are not calibrated probabilities.
- Predictions require actual delivery time.
- Model is intended for risk screening, not automatic refund approval.