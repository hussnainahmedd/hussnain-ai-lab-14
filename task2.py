import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv("iris.csv")
X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)

print("Train rows:", len(X_train), " Test rows:", len(X_test))

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Train accuracy:", round(model.score(X_train, y_train), 4))
print("Test accuracy:", round(model.score(X_test, y_test), 4))
print("\nConfusion matrix (rows = actual, columns = predicted)")
print("Classes:", list(model.classes_))
print(confusion_matrix(y_test, pred, labels=model.classes_))
print("\nClassification report")
print(classification_report(y_test, pred, digits=3))
