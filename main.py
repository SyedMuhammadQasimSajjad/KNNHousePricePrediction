import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("Property.csv", sep=";")
total_raw = len(df)

df = df[(df["purpose"] == "For Sale") & (df["property_type"] == "House")]
df = df[df["city"].isin(["Islamabad", "Rawalpindi"])].copy()

parts = df["area"].str.split(" ", expand=True)
num = pd.to_numeric(parts[0].str.replace(",", ""), errors="coerce")
df["marla"] = num.where(parts[1] != "Kanal", num * 20.0)

df = df[["marla", "bedrooms", "baths", "latitude", "longitude", "price"]].dropna()
df = df[(df["marla"] > 0) & (df["marla"] <= 40) & (df["price"] >= 1000000) & (df["bedrooms"] > 0)]

X = torch.tensor(df[["marla", "bedrooms", "baths", "latitude", "longitude"]].values, dtype=torch.float32)
y = torch.tensor((df["price"] / 100000.0).values, dtype=torch.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

x_min = X_train.min(dim=0).values
x_max = X_train.max(dim=0).values

X_train_norm = (X_train - x_min) / (x_max - x_min)
X_test_norm = (X_test - x_min) / (x_max - x_min)

distances = torch.cdist(X_test_norm, X_train_norm)
top_dist, top_idx = torch.topk(distances, k=5, largest=False, dim=1)

weights = 1.0 / (top_dist + 1e-6)
y_pred = torch.sum(weights * y_train[top_idx], dim=1) / torch.sum(weights, dim=1)

actual = y_test.numpy()
predicted = y_pred.numpy()

r2 = r2_score(actual, predicted)
mae = mean_absolute_error(actual, predicted)

print(f"Total Raw Records in CSV: {total_raw:,}")
print(f"Filtered Clean Records:   {len(df):,}")
print(f"Training Records (80%):   {len(X_train):,}")
print(f"Testing Records (20%):    {len(X_test):,}")
print("Sample Actual (Lakh PKR):   ", [round(v, 1) for v in y_test[:5].tolist()])
print("Sample Predicted (Lakh PKR):", [round(v, 1) for v in y_pred[:5].tolist()])
print(f"R2 Accuracy:              {r2 * 100:.2f}%")
print(f"Mean Abs Error:           {mae:.2f} Lakh PKR")

plt.figure(figsize=(8, 5.5))
plt.scatter(actual, predicted, alpha=0.35, color="#1E293B", edgecolors="none", s=22, label="Test Houses (n=3,973)")
max_val = max(actual.max(), predicted.max())
plt.plot([0, max_val], [0, max_val], color="#DC2626", linestyle="--", linewidth=1.8, label="Ideal Prediction (Actual = Predicted)")
plt.title(f"KNN House Price Prediction (R2 = {r2 * 100:.2f}%, MAE = {mae:.2f} Lakh PKR)", fontsize=12, fontweight="bold")
plt.xlabel("Actual Price (Lakh PKR)", fontsize=10)
plt.ylabel("Predicted Price (Lakh PKR)", fontsize=10)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()