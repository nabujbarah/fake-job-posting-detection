import os
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report



os.makedirs("outputs", exist_ok=True)


df = pd.read_csv("data/fake_job_postings.csv")

print("Original dataset shape:", df.shape)
print("\nOriginal columns:")
print(df.columns.tolist())

print("\nMissing values before preprocessing:")
print(df.isnull().sum())


df = df.drop(columns=["job_id"], errors="ignore")


text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]


for column in text_columns:
    if column in df.columns:
        df[column] = df[column].fillna("")


categorical_columns = [
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]


for column in categorical_columns:
    if column in df.columns:
        df[column] = df[column].fillna("Unknown")


numeric_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = df[column].fillna(0)


df["combined_text"] = ""

for column in text_columns:
    if column in df.columns:
        df["combined_text"] += df[column] + " "


df["combined_text"] = df["combined_text"].str.lower()
df["combined_text"] = df["combined_text"].str.replace(r"[^a-zA-Z0-9\s]", " ", regex=True)
df["combined_text"] = df["combined_text"].str.replace(r"\s+", " ", regex=True).str.strip()


existing_categorical_columns = [
    column for column in categorical_columns if column in df.columns
]

categorical_encoded = pd.get_dummies(
    df[existing_categorical_columns],
    drop_first=True
)


existing_numeric_columns = [
    column for column in numeric_columns if column in df.columns
]


preprocessed_df = pd.concat(
    [
        df[["combined_text"]],
        df[existing_numeric_columns],
        categorical_encoded,
        df[["fraudulent"]]
    ],
    axis=1
)


preprocessed_df.to_csv(
    "outputs/preprocessed_fake_job_postings.csv",
    index=False
)

print("\nPreprocessed dataset shape:", preprocessed_df.shape)
print("\nMissing values after preprocessing:")
print(preprocessed_df.isnull().sum().sum())

print("\nPreprocessed dataset saved to:")
print("outputs/preprocessed_fake_job_postings.csv")


X = df["combined_text"]
y = df["fraudulent"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


model_pipeline = Pipeline(
    steps=[
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]
)

print("\nAI/ML algorithm built successfully.")
print("Algorithm: TF-IDF Vectorizer + Logistic Regression Classifier")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

model_pipeline.fit(X_train, y_train)

print("\nModel training completed successfully.")
print("The Logistic Regression model was trained using the TF-IDF features from the job posting text.")




y_pred = model_pipeline.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


with open("outputs/model_evaluation_results.txt", "w") as file:
    file.write("Model Evaluation Results\n")
    file.write("------------------------\n")
    file.write(f"Accuracy: {round(accuracy, 4)}\n")
    file.write(f"Precision: {round(precision, 4)}\n")
    file.write(f"Recall: {round(recall, 4)}\n")
    file.write(f"F1 Score: {round(f1, 4)}\n")
    file.write("\nConfusion Matrix:\n")
    file.write(str(conf_matrix))
    file.write("\n\nClassification Report:\n")
    file.write(classification_report(y_test, y_pred))

print("\nEvaluation results saved to:")
print("outputs/model_evaluation_results.txt")


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_f1_scores = cross_val_score(
    model_pipeline,
    X,
    y,
    cv=cv,
    scoring="f1"
)

cv_accuracy_scores = cross_val_score(
    model_pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\nCross-Validation Results:")
print("F1 Scores:", cv_f1_scores)
print("Mean F1 Score:", round(cv_f1_scores.mean(), 4))
print("Accuracy Scores:", cv_accuracy_scores)
print("Mean Accuracy:", round(cv_accuracy_scores.mean(), 4))


with open("outputs/cross_validation_results.txt", "w") as file:
    file.write("Cross-Validation Results\n")
    file.write("------------------------\n")
    file.write(f"F1 Scores: {cv_f1_scores}\n")
    file.write(f"Mean F1 Score: {round(cv_f1_scores.mean(), 4)}\n")
    file.write(f"Accuracy Scores: {cv_accuracy_scores}\n")
    file.write(f"Mean Accuracy: {round(cv_accuracy_scores.mean(), 4)}\n")

print("\nCross-validation results saved to:")
print("outputs/cross_validation_results.txt")


param_grid = {
    "tfidf__max_features": [3000, 5000, 7000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}


grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)


grid_search.fit(X_train, y_train)


best_model = grid_search.best_estimator_


optimized_predictions = best_model.predict(X_test)

optimized_accuracy = accuracy_score(y_test, optimized_predictions)
optimized_precision = precision_score(y_test, optimized_predictions)
optimized_recall = recall_score(y_test, optimized_predictions)
optimized_f1 = f1_score(y_test, optimized_predictions)
optimized_conf_matrix = confusion_matrix(y_test, optimized_predictions)

print("\nHyperparameter Tuning Results:")
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation F1 Score:", round(grid_search.best_score_, 4))

print("\nOptimized Model Evaluation Results:")
print("Accuracy:", round(optimized_accuracy, 4))
print("Precision:", round(optimized_precision, 4))
print("Recall:", round(optimized_recall, 4))
print("F1 Score:", round(optimized_f1, 4))

print("\nOptimized Confusion Matrix:")
print(optimized_conf_matrix)

print("\nOptimized Classification Report:")
print(classification_report(y_test, optimized_predictions))


with open("outputs/hyperparameter_tuning_results.txt", "w") as file:
    file.write("Hyperparameter Tuning Results\n")
    file.write("-----------------------------\n")
    file.write(f"Best Parameters: {grid_search.best_params_}\n")
    file.write(f"Best Cross-Validation F1 Score: {round(grid_search.best_score_, 4)}\n")
    file.write("\nOptimized Model Evaluation Results\n")
    file.write("----------------------------------\n")
    file.write(f"Accuracy: {round(optimized_accuracy, 4)}\n")
    file.write(f"Precision: {round(optimized_precision, 4)}\n")
    file.write(f"Recall: {round(optimized_recall, 4)}\n")
    file.write(f"F1 Score: {round(optimized_f1, 4)}\n")
    file.write("\nOptimized Confusion Matrix:\n")
    file.write(str(optimized_conf_matrix))
    file.write("\n\nOptimized Classification Report:\n")
    file.write(classification_report(y_test, optimized_predictions))

print("\nHyperparameter tuning results saved to:")
print("outputs/hyperparameter_tuning_results.txt")