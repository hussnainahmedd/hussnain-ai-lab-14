import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = pd.read_csv("wine.csv")
X = df.drop(columns="target")
y = df["target"]

print("5-fold cross-validation on wine.csv (scaled KNN)")
print("k    mean accuracy")
best_k, best_score = None, 0
for k in [1, 3, 5, 7, 9, 11, 13, 15]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{k:<4d} {scores.mean():.4f}   folds={ [round(float(s), 3) for s in scores] }")
    if scores.mean() > best_score:
        best_k, best_score = k, scores.mean()

print("\nBest k:", best_k, "with mean CV accuracy:", round(best_score, 4))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)
final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
final.fit(X_train, y_train)
print("Final model test accuracy:", round(final.score(X_test, y_test), 4))
