# Diabetic Retinopathy Severity Classification (RetinaMNIST)

## What this is

A coursework project comparing classical machine learning baselines against a convolutional neural network for classifying diabetic retinopathy severity from retinal fundus images, using the [RetinaMNIST](https://medmnist.com/) dataset (5 ordinal severity classes, from no retinopathy to proliferative disease). Because the classes are ordinal (a prediction 1 class off is a smaller error than 3 classes off) and imbalanced, the project uses ordinal-aware metrics throughout rather than plain accuracy. `ordinal_regression_decision_report.pdf` is the full write-up: design decisions and their justification, hyperparameter tuning, results, and a critical discussion of limitations.

## What I did

- **Data exploration** (`data_exploration.ipynb`): inspected class distributions across train/val/test splits (which are imbalanced and similar in shape across splits) and visualized example images at full resolution.
- **Preprocessing pipeline** (`utils.py`) — computed per-channel normalization statistics from the training set, built both PyTorch `DataLoader`s (for the CNN) and flattened, normalized numpy arrays (for the sklearn baselines) from the same underlying data.
- **Classical baselines**: trained and tuned four sklearn models, each with the same evaluation pipeline:
  - **`base_knn.py`**: k-nearest neighbors, tuning `k` over a grid via validation accuracy.
  - **`base_logreg.py`**: logistic regression with class-balanced weighting.
  - **`base_rf.py`**: random forest with class-balanced weighting.
  - **`base_svc.py`**: linear SVM, tuning the regularization strength `C` via validation accuracy.
- **CNN** (`neural_net.py`, `cnn_train_validation.py`, `cnn_test_performance.py`): a small convolutional network trained with a class-weighted loss to counter class imbalance, with a grid search over dropout rate and learning rate, saving the best checkpoint by validation loss, then evaluated on the held-out test set.
- **Evaluation** — every model (baselines and CNN alike) is scored on: standard accuracy, one-off accuracy (credit for being within one class), average and maximum mean absolute error (AMAE/MMAE: ordinal-aware error metrics), quadratic weighted kappa, and a confusion matrix plot.

## Results

On the held-out test set, Random Forest was the strongest baseline (accuracy 0.483, QWK 0.527), narrowly outperforming the CNN (accuracy 0.473, QWK 0.485), but the CNN produced lower-severity prediction errors on average (AMAE 1.09 vs. 1.12), meaning its mistakes tended to be closer to the true class. Adding class-weighting to the CNN's loss function traded a drop in raw accuracy (0.60 → 0.50) for a large gain across every ordinal-aware metric (QWK 0.61 → 0.71 on validation), a trade-off worth making given the clinical cost of being far off on severity. Both approaches performed below the published RetinaMNIST benchmarks (ResNet-18/50, AutoML: ~0.52–0.53 accuracy), which the report attributes to the small 28×28 image resolution and limited training data, and it notes ordinal regression on this dataset appears to be a genuinely hard task even for strong benchmark models.

## Repo structure

```
src/
├── data_exploration.ipynb      # class distribution & image inspection
├── utils.py                    # shared data loading/preprocessing (imported by all scripts below)
├── neural_net.py                # CNN architecture (imported by the two cnn_ scripts)
├── base_knn.py
├── base_logreg.py
├── base_rf.py
├── base_svc.py
├── cnn_train_validation.py     # CNN hyperparameter search + training
└── cnn_test_performance.py     # loads the best saved CNN checkpoint and evaluates on the test set
outputs/                        # confusion matrix plots and saved model checkpoints land here
requirements.txt
ordinal_regression_decision_report.pdf   # full write-up: methods, results, and discussion
```

Run the `base_*.py` scripts and `cnn_train_validation.py` (in that order, then `cnn_test_performance.py`) from inside `src/`, since they write results to `../outputs/`.

## Tools

Python · PyTorch · scikit-learn · medmnist · dlordinal · matplotlib · numpy

## Notes

This was a coursework project, not a production system. It's shared here to demonstrate a fair, apples-to-apples comparison across model families (from KNN to a CNN) on a real medical imaging task, with evaluation that reflects the ordinal, imbalanced nature of the labels rather than defaulting to plain accuracy.
