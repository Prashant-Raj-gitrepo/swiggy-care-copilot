# Customer Segmentation

Unique customers: 1048
Selected K: 6
Random state: 42

## Clustering features

- orders_last_90d
- avg_order_value_inr
- customer_tenure_days

## K-Means comparison

```text
 k   inertia  silhouette
 2 2470.4071      0.2088
 3 2016.2344      0.2097
 4 1682.1849      0.2174
 5 1486.5525      0.2145
 6 1323.0377      0.2213
```

## Segment profiles

```text
                  customers  avg_orders_90d  avg_order_value  avg_tenure_days
customer_segment                                                             
0                       207           19.90           428.46           911.63
1                       202           15.80           607.65           549.60
2                       124           10.32           400.12           727.47
3                       182           23.53           612.01           820.82
4                       193           13.02           605.23           955.73
5                       140           21.29           436.91           463.66
```

## Methodology

- Removed exact duplicate orders.
- Aggregated features using customer-level means.
- Standardised features before clustering.
- Selected K using maximum silhouette score.

## Limitations

- Customer data is synthetic.
- Segment IDs are arbitrary cluster labels.
- Clusters are descriptive, not causal.
- Full-dataset clustering is exploratory;
  predictive evaluation requires train-only fitting.