"""Train the Titanic survival classifier and save it with joblib."""
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

FEATURES = ["pclass", "sex", "age", "fare"]

df = sns.load_dataset("titanic")[["survived"] + FEATURES].dropna()
df["sex"] = (df["sex"] == "female").astype(int)  # female = 1, male = 0
X, y = df[FEATURES], df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print("Test accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 3))

joblib.dump(model, "model.joblib")
print("Saved model.joblib with feature order:", FEATURES)
