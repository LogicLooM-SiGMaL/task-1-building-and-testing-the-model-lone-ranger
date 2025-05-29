# Please write your code for the best performing system here ...
import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score

# Load the datasets
train_df = pd.read_csv("Hazards_LABELLED_TRAIN.csv", on_bad_lines='skip')  # pandas >= 1.3
test_df = pd.read_csv("Hazards_UNLABELLED_TEST.csv")

# Combine title and report text
def preprocess(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

train_df["full_text"] = (train_df["title"] + " " + train_df["text"]).apply(preprocess)
test_df["full_text"] = (test_df["title"] + " " + test_df["text"]).apply(preprocess)

# Label Encoding
hazard_encoder = LabelEncoder()
product_encoder = LabelEncoder()
train_df["hazard_encoded"] = hazard_encoder.fit_transform(train_df["hazard-type"])
train_df["product_encoded"] = product_encoder.fit_transform(train_df["product-category"])

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    train_df["full_text"],
    train_df[["hazard_encoded", "product_encoded"]],
    test_size=0.2,
    random_state=42,
    stratify=train_df["hazard_encoded"]
)

# Define classifiers
models = {
    "LogisticRegression": LogisticRegression(
        class_weight='balanced', C=1.0, solver='saga', max_iter=1000, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        objective='multi:softmax',
        eval_metric='mlogloss',
        use_label_encoder=False,
        max_depth=10,
        n_estimators=200,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
}

# Evaluate all classifiers
for name, clf in models.items():
    print(f"\n🧪 Training {name} model...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words="english",
            sublinear_tf=True
        )),
        ("clf", MultiOutputClassifier(clf))
    ])

    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)

    f1_hazard = f1_score(y_val["hazard_encoded"], val_preds[:, 0], average="macro")
    f1_product = f1_score(y_val["product_encoded"], val_preds[:, 1], average="macro")
    f1_macro_avg = (f1_hazard + f1_product) / 2

    print(f"✅ {name} - F1 Score - Hazard: {round(f1_hazard, 4)}")
    print(f"✅ {name} - F1 Score - Product: {round(f1_product, 4)}")
    print(f"✅ {name} - Macro Avg F1 Score: {round(f1_macro_avg, 4)}")

# You can also choose one model to use for test predictions
final_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),
        stop_words="english",
        sublinear_tf=True
    )),
    ("clf", MultiOutputClassifier(models["XGBoost"]))  # Change here: "LogisticRegression", "RandomForest", or "XGBoost"
])

final_model.fit(X_train, y_train)
test_preds = final_model.predict(test_df["full_text"])

test_df["hazard"] = hazard_encoder.inverse_transform(test_preds[:, 0])
test_df["product"] = product_encoder.inverse_transform(test_preds[:, 1])

# Prepare submission
submission_df = test_df[["ID", "hazard", "product"]]
submission_df.to_csv("final_submission.csv", index=False)
print("✅ Final submission file saved as 'final_submission.csv'")
