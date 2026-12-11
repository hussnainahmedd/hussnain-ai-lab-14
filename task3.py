import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

df = pd.read_csv("wine.csv")
X = df.drop(columns="target")
y = df["target"]

print("Feature ranges are very different:")
for col in ["alcohol", "magnesium", "proline", "hue"]:
    print(f"  {col:10s} min={X[col].min():8.2f}  max={X[col].max():8.2f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)

raw = KNeighborsClassifier(n_neighbors=5)
raw.fit(X_train, y_train)
print("\nKNN (k=5) WITHOUT scaling")
print("Test accuracy:", round(raw.score(X_test, y_test), 4))

scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
scaled.fit(X_train, y_train)
pred = scaled.predict(X_test)
print("\nKNN (k=5) WITH StandardScaler")
print("Test accuracy:", round(scaled.score(X_test, y_test), 4))
print("\nConfusion matrix (scaled model)")
print("Classes:", list(scaled.classes_))
print(confusion_matrix(y_test, pred, labels=scaled.classes_))
