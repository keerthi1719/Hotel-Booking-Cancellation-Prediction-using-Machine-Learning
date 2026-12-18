# Hotel Booking Cancellation Prediction

A supervised machine learning project that predicts whether a hotel booking is likely to be canceled or not. The project compares four classification algorithms and provides an interactive Streamlit application for making predictions from booking details.

## Project Overview

The model is trained using the hotel booking demand dataset included in this repository.

- **Dataset size:** 119,390 records
- **Original dataset columns:** 32
- **Target column:** `is_canceled`
  - `0`: Not canceled
  - `1`: Canceled
- **Selected model:** XGBoost
- **Application:** Streamlit

The notebook removes `reservation_status` and `reservation_status_date` from the input features because these fields can reveal the outcome of a booking and cause target leakage. It also creates two additional features: `total_nights` and `total_guest`.

## Machine Learning Workflow

1. Load and inspect the hotel booking dataset.
2. Explore missing values, duplicates, target distribution, and feature relationships.
3. Remove target-leakage columns.
4. Create `total_nights` and `total_guest` features.
5. Separate features (`X`) and target (`y`).
6. Split the data into training and testing sets using an 80:20 split.
7. Preprocess numerical and categorical columns:
   - Numerical: median imputation and standard scaling.
   - Categorical: fill missing values with `Unknown` and one-hot encode unknown-safe categories.
8. Train and compare classification algorithms.
9. Evaluate the models using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
10. Save the selected model using Joblib.
11. Use the saved model in the Streamlit application.

## Models Compared

The notebook compares:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- XGBoost Classifier

### Recorded Test Results

The following metrics are taken from the outputs saved in the supplied notebook. They have not been independently rerun.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 81.67% | 74.05% | 78.83% | 76.37% | 90.26% |
| Random Forest | 86.90% | 81.84% | 83.71% | 82.76% | 94.35% |
| Decision Tree | 83.33% | 74.09% | 85.54% | 79.40% | 92.33% |
| XGBoost | **88.17%** | **86.09%** | 81.73% | **83.85%** | **95.37%** |

XGBoost was selected as the best model based on the highest recorded accuracy. Accuracy alone does not capture every business cost: false predictions should also be considered when evaluating a cancellation-risk system.

## Project Structure

```text
classification/
├── app.py
├── Classification.ipynb
├── hotel_bookings.csv
├── models/
│   └── best_classification_model.pkl
├── README.md
├── requirements.txt
└── .gitignore
```

Keep only one copy of the trained model, under `models/`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Replace the URL and repository name with your own GitHub details.

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser. Enter the booking information and select **Predict Cancellation** to view the model prediction.

## Run the Notebook

Open `Classification.ipynb` using Jupyter Notebook or VS Code.

Make sure the notebook reads the dataset using a project-relative path:

```python
df = pd.read_csv("hotel_bookings.csv")
```

Run the notebook cells in order to reproduce the data analysis, preprocessing, model comparison, evaluation, and model export.

## Streamlit Cloud Deployment

1. Push the project to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in using GitHub.
4. Select **Create app** and choose your repository.
5. Set the main file path to `app.py`.
6. Deploy the application.

Before deployment, ensure that `app.py` loads the model from the repository-relative path:

```python
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_classification_model.pkl"
model = joblib.load(MODEL_PATH)
```

## Important Notes

- The saved model is a Python pickle-based artifact. Load it only from a trusted source.
- The versions of Python and the libraries used to train the model should be compatible with the deployment environment. If loading fails because of a version mismatch, recreate the model in the deployment environment using a compatible dependency set.
- The app's input fields must match the features and preprocessing expected by the trained pipeline. If the training pipeline changes, update the app input data accordingly.
- The notebook's saved metrics are historical outputs. Re-run the notebook to verify results after changing preprocessing, data, or model settings.
- This model provides a prediction, not a guarantee that a booking will be canceled.

## Future Improvements

- Display cancellation probability and a clear risk category.
- Add model explainability using feature importance or SHAP.
- Add input validation and clearer error handling.
- Compare models using cross-validation and tune hyperparameters.
- Add tests to verify that application inputs match the model's expected features.

## Author

Add your name, GitHub profile, and contact details here.
