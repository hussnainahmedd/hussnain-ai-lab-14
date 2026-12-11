import pandas as pd

for name in ["iris.csv", "wine.csv", "cancer.csv"]:
    df = pd.read_csv(name)
    features = df.drop(columns="target")

    print("=" * 55)
    print(name)
    print("Shape (rows, columns):", df.shape)
    print("Number of features:", features.shape[1])
    print("Missing values:", int(df.isna().sum().sum()))
    print("Classes:")
    print(df["target"].value_counts().to_string())
    print("First features:", list(features.columns[:4]))
