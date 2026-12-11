import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, recall_score

df = pd.read_csv("cancer.csv")
X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)

print("Train rows:", len(X_train), " Test rows:", len(X_test))
print("Test classes:", y_test.value_counts().to_dict())
print()

models = {
    "KNN (k=5, scaled)": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Logistic Regression (scaled)": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = model.score(X_test, y_test)
    rec = recall_score(y_test, pred, pos_label="malignant")
    results[name] = (acc, rec, pred)
    print(f"{name:32s} accuracy={acc:.4f}  malignant recall={rec:.4f}")

best = max(results, key=lambda n: results[n][0])
print("\nBest model:", best)
print("\nConfusion matrix (rows = actual, columns = predicted)")
print("Classes: ['benign', 'malignant']")
print(confusion_matrix(y_test, results[best][2], labels=["benign", "malignant"]))
