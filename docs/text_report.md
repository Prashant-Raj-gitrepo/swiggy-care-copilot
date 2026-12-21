# Ticket Text Classification

## Dataset and splitting

Total tickets: 900
Underlying templates: 72
Training tickets: 577
Validation tickets: 160
Testing tickets: 163
Template overlap: 0

## Preprocessing

- Regex cleaning and tokenisation.
- Stop-word removal with negation preserved.
- Porter stemming for traditional NLP.
- Original sentence text for MiniLM.

## Bag-of-Words demonstration

```text
 bad  delayed  delivery  food  late  quality
   0        0         1     1     1        0
   0        1         1     1     0        0
   1        0         0     1     0        1
```

## TF-IDF demonstration

```text
   bad  delayed  delivery   food   late  quality
0.0000   0.0000    0.5478 0.4254 0.7203   0.0000
0.0000   0.7203    0.5478 0.4254 0.0000   0.0000
0.6525   0.0000    0.0000 0.3854 0.0000   0.6525
```

Term: delivery
Term frequency: 0.3333
Document frequency: 2
Smoothed IDF: 1.2877
Manual TF-IDF: 0.4292
L2-normalised TF-IDF: 0.5478
Sklearn TF-IDF: 0.5478

## Model comparison

```text
 model  validation_macro_f1  test_accuracy  test_macro_f1
TF-IDF               0.6053         0.4601         0.4165
   MLP               0.8864         0.8405         0.7631
```

Selected champion: MLP
Logistic Regression C: 0.1
MLP epochs trained: 100
MLP best checkpoint: epoch 100

## TF-IDF classification report

```text
               precision    recall  f1-score   support

 Cancellation       0.76      1.00      0.86        22
 Food Quality       0.00      0.00      0.00        33
Late Delivery       0.33      0.54      0.41        26
 Missing Item       0.94      0.55      0.69        31
Payment Issue       0.09      0.04      0.05        26
   Wrong Item       0.34      0.84      0.48        25

     accuracy                           0.46       163
    macro avg       0.41      0.49      0.42       163
 weighted avg       0.40      0.46      0.40       163

```

## TF-IDF confusion matrix

Label order: ['Cancellation', 'Food Quality', 'Late Delivery', 'Missing Item', 'Payment Issue', 'Wrong Item']
```text
[[22, 0, 0, 0, 0, 0], [3, 0, 18, 0, 0, 12], [0, 0, 14, 0, 10, 2], [1, 0, 0, 17, 0, 13], [0, 0, 11, 0, 1, 14], [3, 0, 0, 1, 0, 21]]
```

## MLP classification report

```text
               precision    recall  f1-score   support

 Cancellation       0.76      1.00      0.86        22
 Food Quality       0.86      0.97      0.91        33
Late Delivery       0.87      1.00      0.93        26
 Missing Item       0.78      1.00      0.87        31
Payment Issue       1.00      1.00      1.00        26
   Wrong Item       0.00      0.00      0.00        25

     accuracy                           0.84       163
    macro avg       0.71      0.83      0.76       163
 weighted avg       0.72      0.84      0.78       163

```

## MLP confusion matrix

Label order: ['Cancellation', 'Food Quality', 'Late Delivery', 'Missing Item', 'Payment Issue', 'Wrong Item']
```text
[[22, 0, 0, 0, 0, 0], [0, 32, 0, 0, 0, 1], [0, 0, 26, 0, 0, 0], [0, 0, 0, 31, 0, 0], [0, 0, 0, 0, 26, 0], [7, 5, 4, 9, 0, 0]]
```

## TF-IDF error examples

```text
                                                                           ticket_text      category   template_group     predicted
                          Hi, The rider has not reached my location. I need an update. Late Delivery Late Delivery_06 Payment Issue
I need assistance. I received the main course without the extras. Please resolve this.  Missing Item  Missing Item_09  Cancellation
        I need assistance. I requested rice but received noodles. Please resolve this.    Wrong Item    Wrong Item_05  Missing Item
                 I have a complaint. The food arrived cold and stale. Can you help me?  Food Quality  Food Quality_00 Late Delivery
                       I need assistance. The chicken is undercooked. Can you help me?  Food Quality  Food Quality_03  Cancellation
```

## MLP error examples

```text
                                                                   ticket_text     category  template_group    predicted
                Hi, The restaurant mixed up my selection. Please resolve this.   Wrong Item   Wrong Item_09 Cancellation
I need assistance. I requested rice but received noodles. Please resolve this.   Wrong Item   Wrong Item_05 Missing Item
                                                   The chicken is undercooked. Food Quality Food Quality_03   Wrong Item
```

## Target assessment

TF-IDF macro-F1 target: 0.85
Observed: 0.4165
Target achieved: No

## Limitations

- Tickets are synthetic and template-based.
- Only 72 underlying templates exist.
- Held-out templates reduce direct leakage.
- Real-world generalisation is unverified.
- Confidence scores are not calibrated.
- Champion selected on validation macro-F1.
- TF-IDF is refitted on train and validation;
  MLP retains its best validation checkpoint.
- Fewer than five distinct errors may exist.