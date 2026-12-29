# Validation comparison: Mermaid charts

These charts show the initial cross-validation runs, not test results. Patient and image overlap risks remain unresolved.
Values are rounded to six decimal places; see [the CSV](validation_metrics.csv) for per-fold values and summary statistics.

## Mean validation metrics

BA = balanced accuracy, Acc = accuracy, Prec = pneumonia precision, P Rec = pneumonia recall, N Rec = normal recall.

```mermaid
xychart-beta
    title "DenseNet121: mean validation metrics"
    x-axis "Metric" ["BA", "Acc", "Prec", "P Rec", "N Rec", "F1", "ROC-AUC"]
    y-axis "Score" 0 --> 1.000000
    bar [0.983538, 0.986772, 0.992022, 0.990193, 0.976883, 0.991096, 0.999284]
```

```mermaid
xychart-beta
    title "ViT: mean validation metrics"
    x-axis "Metric" ["BA", "Acc", "Prec", "P Rec", "N Rec", "F1", "ROC-AUC"]
    y-axis "Score" 0 --> 1.000000
    bar [0.957302, 0.956485, 0.986187, 0.955618, 0.958986, 0.969860, 0.998192]
```

## Final-epoch balanced accuracy by fold

```mermaid
xychart-beta
    title "DenseNet121: validation folds"
    x-axis "Fold" ["1", "2", "3"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    bar [0.987484, 0.989372, 0.973759]
```

```mermaid
xychart-beta
    title "ViT: validation folds"
    x-axis "Fold" ["1", "2", "3"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    bar [0.947411, 0.984638, 0.939857]
```

## Loss by epoch

Bars show training loss; the line shows validation loss. Vertical scales differ between charts.

```mermaid
xychart-beta
    title "DenseNet121: fold 1 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.140000
    bar [0.135579, 0.083473, 0.062462, 0.041908, 0.042784]
    line [0.055095, 0.037037, 0.037543, 0.047898, 0.030963]
```

```mermaid
xychart-beta
    title "DenseNet121: fold 2 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.140000
    bar [0.131163, 0.080362, 0.063104, 0.043505, 0.035911]
    line [0.056141, 0.049110, 0.063383, 0.034335, 0.026038]
```

```mermaid
xychart-beta
    title "DenseNet121: fold 3 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.120000
    bar [0.119673, 0.071299, 0.053573, 0.038686, 0.032263]
    line [0.070311, 0.064160, 0.055276, 0.073254, 0.045479]
```

```mermaid
xychart-beta
    title "ViT: fold 1 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.200000
    bar [0.158438, 0.077715, 0.059224, 0.044025, 0.048570]
    line [0.067532, 0.073867, 0.061230, 0.048371, 0.198845]
```

```mermaid
xychart-beta
    title "ViT: fold 2 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.150000
    bar [0.148632, 0.076026, 0.066408, 0.044910, 0.049419]
    line [0.065009, 0.045598, 0.048460, 0.042201, 0.048046]
```

```mermaid
xychart-beta
    title "ViT: fold 3 loss"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Loss" 0 --> 0.150000
    bar [0.146523, 0.074452, 0.042466, 0.054881, 0.032081]
    line [0.141475, 0.067849, 0.103727, 0.121874, 0.089600]
```

## Validation balanced accuracy by epoch

```mermaid
xychart-beta
    title "DenseNet121: fold 1 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.984001, 0.983396, 0.985289, 0.982108, 0.987484]
```

```mermaid
xychart-beta
    title "DenseNet121: fold 2 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.971906, 0.968249, 0.980722, 0.983866, 0.989372]
```

```mermaid
xychart-beta
    title "DenseNet121: fold 3 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.972645, 0.970021, 0.974623, 0.976690, 0.973759]
```

```mermaid
xychart-beta
    title "ViT: fold 1 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.960765, 0.979744, 0.958571, 0.983916, 0.947411]
```

```mermaid
xychart-beta
    title "ViT: fold 2 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.976721, 0.970099, 0.985757, 0.988037, 0.984638]
```

```mermaid
xychart-beta
    title "ViT: fold 3 balanced accuracy"
    x-axis "Epoch" ["1", "2", "3", "4", "5"]
    y-axis "Balanced accuracy" 0 --> 1.000000
    line [0.962673, 0.968039, 0.972348, 0.974888, 0.939857]
```
