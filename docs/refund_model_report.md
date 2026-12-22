# Refund Risk Modelling Report

Champion: Random Forest
Random state: 42
Training rows: 3200
Testing rows: 800
Selected threshold: 0.4

## Cross-validation comparison

```text
                 model  cv_roc_auc_mean  cv_roc_auc_std
         Random Forest           0.6807          0.0460
               XGBoost           0.6650          0.0450
Logistic Regression L1           0.6649          0.0363
Logistic Regression L2           0.6625          0.0356
```

## L1 and L2 regularisation

```text
penalty  total_coefficients  zero_coefficients
     l1                  54                 12
     l2                  54                  1
```

## Threshold cost analysis

```text
 threshold  precision  recall     f1   fp  fn  cost_inr
       0.2     0.1069  0.9971 0.1931 2848   1     42840
       0.3     0.1186  0.9006 0.2097 2288  34     38400
       0.4     0.1604  0.7251 0.2627 1298  94     30750
       0.5     0.2060  0.4444 0.2815  586 190     31590
```

## Final test metrics

```text
 threshold  accuracy  precision  recall     f1  roc_auc  average_precision  tn  fp  fn  tp  cost_inr
       0.4    0.5238     0.1337  0.6353 0.2209   0.6267             0.1932 365 350  31  54      8970
```

## RF impurity importance

```text
                                   feature  importance
                  numerical__delay_minutes      0.1906
            numerical__actual_delivery_min      0.1227
              numerical__restaurant_rating      0.0900
                        numerical__is_late      0.0721
                numerical__order_value_inr      0.0503
           numerical__delivery_distance_km      0.0399
            numerical__avg_order_value_inr      0.0397
                 numerical__value_per_item      0.0387
           numerical__customer_tenure_days      0.0367
               numerical__promised_eta_min      0.0360
                   numerical__customer_age      0.0293
                numerical__orders_last_90d      0.0292
                      numerical__order_day      0.0266
                    numerical__order_month      0.0236
                     numerical__order_hour      0.0207
                  numerical__order_weekday      0.0174
                    numerical__items_count      0.0141
                categorical__weather_Clear      0.0079
                   categorical__city_Delhi      0.0060
          categorical__payment_mode_Wallet      0.0050
                  categorical__city_Jaipur      0.0049
                  categorical__city_Mumbai      0.0046
    categorical__cuisine_category_Desserts      0.0043
             categorical__payment_mode_UPI      0.0043
      categorical__payment_mode_Debit Card      0.0043
     categorical__membership_level_Regular      0.0042
             categorical__city_tier_Tier-2      0.0041
                categorical__weather_Rainy      0.0040
      categorical__membership_level_Silver      0.0039
           categorical__customer_segment_4      0.0038
               categorical__weather_Cloudy      0.0037
           categorical__customer_segment_5      0.0035
categorical__cuisine_category_North Indian      0.0035
                  categorical__weather_Hot      0.0034
     categorical__cuisine_category_Italian      0.0033
        categorical__membership_level_Gold      0.0033
    categorical__membership_level_Platinum      0.0033
categorical__cuisine_category_South Indian      0.0031
           categorical__customer_segment_0      0.0030
     categorical__cuisine_category_Chinese      0.0027
           categorical__customer_segment_2      0.0027
               categorical__city_Ahmedabad      0.0026
                 categorical__city_Lucknow      0.0026
            categorical__payment_mode_Cash      0.0025
     categorical__cuisine_category_Biryani      0.0025
                    categorical__city_Pune      0.0025
     categorical__payment_mode_Credit Card      0.0023
              categorical__city_tier_Metro      0.0021
           categorical__customer_segment_3      0.0019
   categorical__cuisine_category_Fast Food      0.0018
               categorical__city_Bengaluru      0.0018
           categorical__customer_segment_1      0.0016
                 categorical__city_Kolkata      0.0016
                     numerical__order_year      0.0000
```

## RF permutation importance

```text
             feature  importance_mean  importance_std
       delay_minutes           0.0548          0.0287
   restaurant_rating           0.0154          0.0089
 actual_delivery_min           0.0068          0.0100
             is_late           0.0029          0.0132
    promised_eta_min           0.0027          0.0020
customer_tenure_days           0.0021          0.0011
             weather           0.0009          0.0010
        customer_age           0.0009          0.0011
     orders_last_90d           0.0006          0.0011
    cuisine_category           0.0006          0.0017
       order_weekday           0.0005          0.0006
      value_per_item           0.0004          0.0021
    customer_segment           0.0002          0.0011
           city_tier           0.0001          0.0004
          order_year           0.0000          0.0000
 avg_order_value_inr          -0.0000          0.0013
                city          -0.0001          0.0010
    membership_level          -0.0001          0.0015
           order_day          -0.0003          0.0010
          order_hour          -0.0005          0.0014
         order_month          -0.0007          0.0018
     order_value_inr          -0.0009          0.0016
         items_count          -0.0018          0.0006
delivery_distance_km          -0.0019          0.0028
        payment_mode          -0.0021          0.0010
```

## Fairness analysis

```text
city_tier  sample_size  positive_cases  predicted_risk_share  recall  precision
    Metro          296              29                0.4966  0.7241     0.1429
   Tier-2          504              56                0.5099  0.5893     0.1284
```

## Random Forest OOB accuracy

0.745

## Fairness gaps

```text
{
    "predicted_risk_share": 0.013299013299013285,
    "recall": 0.13485221674876846,
    "precision": 0.014452473596442472
}
```

## Limitations

- The dataset is synthetic.
- Customer segments were constructed from the full dataset for exploratory analysis.
- This introduces potential information leakage into predictive evaluation.
- Hyperparameter selection and threshold selection reuse training folds.
- Fairness estimates may be unstable for groups with few positive cases.
- Model scores are not calibrated.
- Actual delivery time must be available.
- Predictions support human review, not automatic refund decisions.