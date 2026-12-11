# CS344L AI Lab — Week 14 (Machine Learning)

Datasets: `iris.csv`, `wine.csv`, `cancer.csv` (+ `first_try.py` setup test). Built following `STEPS.txt`: project folder opened in PyCharm, virtualenv created, packages installed once, CSV files kept in the same folder as the `.py` files.

## Setup

```bash
pip install numpy pandas scikit-learn
```

## Files

| File | What it does | Result |
| --- | --- | --- |
| `first_try.py` | Setup test given in the lab package | `(150, 5)`, 50/50/50 classes, test accuracy 1.0 |
| `task1.py` | Explores all three datasets: shape, features, missing values, classes | Iris 150×4, Wine 178×13, Cancer 569×30, no missing values |
| `task2.py` | Iris classification with KNN (k=5), confusion matrix, classification report | Test accuracy 1.0 (45/45 correct) |
| `task3.py` | Wine: KNN without scaling vs with `StandardScaler` | 0.7222 → 0.963 |
| `task4.py` | Cancer: KNN vs Logistic Regression vs Decision Tree, malignant recall | Logistic Regression best, 0.9532, recall 0.9375 |
| `task5.py` | Choosing k with 5-fold cross-validation on wine | Best k=7, CV accuracy 0.9665, test 0.963 |
| `answers.txt` | Text answers for every task | — |

Output screenshots are in `screenshots/`.

## Run

```bash
python task1.py
python task2.py
python task3.py
python task4.py
python task5.py
```

In every dataset the last column `target` is the class and all other columns are features. Splits use `test_size=0.3`, `random_state=0` and `stratify=y`, so class proportions stay the same and results are reproducible.
