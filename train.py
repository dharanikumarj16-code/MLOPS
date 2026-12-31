import json
from datetime import datetime, timezone

import joblib, mlflow, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("trips_100_clean.csv")
X_tr, X_te, y_tr, y_te = train_test_split(df.drop(columns=["delayed"]), df["delayed"], test_size=0.2, stratify=df["delayed"], random_state=42)

models = {
    "logreg": LogisticRegression(max_iter=1000, random_state=42),
    "rf": RandomForestClassifier(n_estimators=100, random_state=42),
    "gb": GradientBoostingClassifier(random_state=42),
}
best = (None, -1.0, None, {})
mlflow.set_experiment("bus-delay-v1")
for name, clf in models.items():
    with mlflow.start_run(run_name=name):
        clf.fit(X_tr, y_tr)
        train_acc = accuracy_score(y_tr, clf.predict(X_tr))
        test_pred = clf.predict(X_te)
        test_acc = accuracy_score(y_te, test_pred)
        f1 = f1_score(y_te, test_pred)
        auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
        metrics = {
            "train_accuracy": round(float(train_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
        }
        print(f"{name:6s} | train_acc={train_acc:.3f} | test_acc={test_acc:.3f} | f1={f1:.3f} | roc_auc={auc:.3f}")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            clf,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        if f1 > best[1]:
            best = (name, f1, clf, metrics)

joblib.dump(best[2], "model.pkl")
meta = {
    "model_name": best[0],
    "estimator": type(best[2]).__name__,
    "trained_at": datetime.now(timezone.utc).isoformat(),
    "metrics": best[3],
    "features": list(X_tr.columns),
}
with open("model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("Winner:", best[0], round(best[1], 3))
