
# DATASET 1: HEALTH INSURANCE CROSS-SELL


# IMPORTS
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# CHECK DATA 
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["Response"].value_counts())
print(df["Response"].value_counts(normalize=True) * 100)


# FEATURES AND TARGET 

X = df.drop(columns=["id", "Response"])
y = df["Response"]


# IDENTIFY COLUMN TYPES 
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns


# PREPROCESSING 
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)


# TRAIN / TEST SPLIT 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])



# MODEL 1: DECISION TREE


decision_tree = Pipeline([
    ("preprocessing", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=8,
        random_state=42,
        class_weight="balanced"
    ))
])

decision_tree.fit(X_train, y_train)

dt_predictions = decision_tree.predict(X_test)
dt_probabilities = decision_tree.predict_proba(X_test)[:, 1]


print("\n======================================")
print("DECISION TREE RESULTS")
print("======================================")

print("Accuracy:",
      round(accuracy_score(y_test, dt_predictions), 4))

print("Precision:",
      round(precision_score(y_test, dt_predictions), 4))

print("Recall:",
      round(recall_score(y_test, dt_predictions), 4))

print("F1 Score:",
      round(f1_score(y_test, dt_predictions), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, dt_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_predictions))

print("\nClassification Report:")
print(classification_report(y_test, dt_predictions))



# MODEL 2: k-NEAREST NEIGHBOURS (kNN)


knn = Pipeline([
    ("preprocessing", preprocessor),
    ("scaling", StandardScaler(with_mean=False)),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

knn.fit(X_train, y_train)

knn_predictions = knn.predict(X_test)
knn_probabilities = knn.predict_proba(X_test)[:, 1]


print("\n======================================")
print("kNN RESULTS")
print("======================================")

print("Accuracy:",
      round(accuracy_score(y_test, knn_predictions), 4))

print("Precision:",
      round(precision_score(y_test, knn_predictions), 4))

print("Recall:",
      round(recall_score(y_test, knn_predictions), 4))

print("F1 Score:",
      round(f1_score(y_test, knn_predictions), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, knn_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, knn_predictions))

print("\nClassification Report:")
print(classification_report(y_test, knn_predictions))



# COMPARISON TABLE


insurance_results = pd.DataFrame({
    "Model": ["Decision Tree", "kNN"],
    "Accuracy": [
        accuracy_score(y_test, dt_predictions),
        accuracy_score(y_test, knn_predictions)
    ],
    "Precision": [
        precision_score(y_test, dt_predictions),
        precision_score(y_test, knn_predictions)
    ],
    "Recall": [
        recall_score(y_test, dt_predictions),
        recall_score(y_test, knn_predictions)
    ],
    "F1": [
        f1_score(y_test, dt_predictions),
        f1_score(y_test, knn_predictions)
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, dt_probabilities),
        roc_auc_score(y_test, knn_probabilities)
    ]
})

print("\n======================================")
print("INSURANCE MODEL COMPARISON")
print("======================================")

print(insurance_results.round(4))











# for second dataset 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("Shape:", df2.shape)
print("Cols:", df2.columns.tolist())
print("Nulls:", df2.isnull().sum())
print("Target:\n", df2["Test Results"].value_counts())
print(df2["Test Results"].value_counts(normalize=True) * 100)

df2["Date of Admission"] = pd.to_datetime(df2["Date of Admission"], errors="coerce")
df2["Discharge Date"] = pd.to_datetime(df2["Discharge Date"], errors="coerce")
df2["Length_of_Stay"] = (df2["Discharge Date"] - df2["Date of Admission"]).dt.days

df2.drop(
    columns=["Name", "Doctor", "Hospital", "Room Number", "Date of Admission", "Discharge Date"],
    inplace=True,
    errors="ignore"
)

X = df2.drop(columns=["Test Results"])
y = df2["Test Results"]

n_cols = X.select_dtypes(include=["int64", "float64"]).columns
c_cols = X.select_dtypes(include=["object"]).columns

imp_n = SimpleImputer(strategy="median")
X_n = imp_n.fit_transform(X[n_cols])

imp_c = SimpleImputer(strategy="most_frequent")
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_c_imp = imp_c.fit_transform(X[c_cols])
X_c = enc.fit_transform(X_c_imp)

X_proc = np.hstack((X_n, X_c))

X_tr, X_te, y_tr, y_te = train_test_split(X_proc, y, test_size=0.20, random_state=42, stratify=y)

print("Train:", X_tr.shape[0])
print("Test:", X_te.shape[0])

dt = DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")
dt.fit(X_tr, y_tr)
p_dt = dt.predict(X_te)

print("DT Acc:", round(accuracy_score(y_te, p_dt), 4))
print("DT Prec:", round(precision_score(y_te, p_dt, average="macro"), 4))
print("DT Rec:", round(recall_score(y_te, p_dt, average="macro"), 4))
print("DT F1:", round(f1_score(y_te, p_dt, average="macro"), 4))
print("DT Matrix:\n", confusion_matrix(y_te, p_dt))
print("DT Report:\n", classification_report(y_te, p_dt))

scl = StandardScaler()
X_tr_s = scl.fit_transform(X_tr)
X_te_s = scl.transform(X_te)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_tr_s, y_tr)
p_knn = knn.predict(X_te_s)

print("KNN Acc:", round(accuracy_score(y_te, p_knn), 4))
print("KNN Prec:", round(precision_score(y_te, p_knn, average="macro"), 4))
print("KNN Rec:", round(recall_score(y_te, p_knn, average="macro"), 4))
print("KNN F1:", round(f1_score(y_te, p_knn, average="macro"), 4))
print("KNN Matrix:\n", confusion_matrix(y_te, p_knn))
print("KNN Report:\n", classification_report(y_te, p_knn))

res = pd.DataFrame({
    "Model": ["Decision Tree", "kNN"],
    "Accuracy": [accuracy_score(y_te, p_dt), accuracy_score(y_te, p_knn)],
    "Macro Precision": [
        precision_score(y_te, p_dt, average="macro"),
        precision_score(y_te, p_knn, average="macro")
    ],
    "Macro Recall": [
        recall_score(y_te, p_dt, average="macro"),
        recall_score(y_te, p_knn, average="macro")
    ],
    "Macro F1": [
        f1_score(y_te, p_dt, average="macro"),
        f1_score(y_te, p_knn, average="macro")
    ]
})

print(res.round(4))