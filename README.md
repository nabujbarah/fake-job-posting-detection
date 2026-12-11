# Fake Job Posting Detection

I built this project for my Advanced AI and Machine Learning course (D683) at Western Governors University. I used a public dataset of about 18,000 job listings to train and compare Python models that flag potentially fraudulent postings.

## What I did

- Cleaned the data, handled missing values, and used TF-IDF to turn job descriptions into features the models could use.
- Compared classification models using cross-validation and tuned their settings to improve performance.
- Evaluated the models using precision, recall, F1 score, and accuracy. Precision measured how often a flagged listing was actually fraudulent, while recall measured how many fraudulent listings the model caught.

## Results

- [Model evaluation](model_evaluation_results.txt)
- [Cross-validation results](cross_validation_results.txt)
- [Hyperparameter tuning results](hyperparameter_tuning_results.txt)

## Project files

- [`fake_job_detection.py`](fake_job_detection.py) contains the code for data preparation, training, and evaluation.
- [`requirements.txt`](requirements.txt) lists the Python packages used in the project.

The dataset is available separately and is required to rerun the analysis.
