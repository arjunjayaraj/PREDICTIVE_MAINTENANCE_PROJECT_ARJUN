# for data manipulation
import pandas as pd
# Import standard scaler for numerical feature normalization
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# Import column transformer to selectively preprocess features
from sklearn.compose import make_column_transformer
# Import pipeline creation helper
from sklearn.pipeline import make_pipeline
# for model training, tuning, and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV # importing gridsearchcv for tuning
from sklearn.metrics import classification_report #Importing for metrics
# for model serialization
import joblib
# for creating a folder
import os # importing Os
import mlflow #importing mlflow

# Configure the MLflow remote server tracking URI
mlflow.set_tracking_uri("file:./mlruns")
# Establish the active experiment name in MLflow
mlflow.set_experiment("PredictiveMaintenanceProd")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
# Load the prepared training features from CSV
Xtrain = pd.read_csv("Xtrain.csv")
# Load the prepared test features from CSV
Xtest  = pd.read_csv("Xtest.csv")
# Load and squeeze the training target into a 1D pandas Series
ytrain = pd.read_csv("ytrain.csv").squeeze()
# Load and squeeze the test target into a 1D pandas Series
ytest  = pd.read_csv("ytest.csv").squeeze()

# List of numerical features in the dataset
numeric_features = [
    "Engine rpm",           # The number of engine revolutions per minute (RPM).
    "Lub oil pressure",     # The pressure of the lubricating oil in the engine.
    "Fuel pressure",        # The pressure at which fuel is supplied to the engine.
    "Coolant pressure",     # The pressure of the engine coolant, affecting engine temperature regulation.
    "lub oil temp",         # The temperature of the lubricating oil, which impacts viscosity and engine performance.
    "Coolant temp"          # The temperature of the engine coolant
]

# Preprocessor
# Map the standard scaler transformation directly onto the numerical variables
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features)
)

# Define base XGBoost Classifier
xgb_model = xgb.XGBClassifier(random_state=42, n_jobs=-1)

# Widen this if you want a more thorough hyperparameter search.
param_grid = {
    'xgbclassifier__n_estimators': [50, 100, 150],
    'xgbclassifier__max_depth': [3, 4, 5],
    'xgbclassifier__learning_rate': [0.05, 0.1, 0.2],
}

# Model pipeline
# Assemble the scaling step and classifier into a pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Start MLflow run
with mlflow.start_run():
    # Hyperparameter tuning
    # Construct the cross-validation parameter grid search using Recall scoring
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="recall", n_jobs=-1)
    # Run the grid search to fit options on the training split
    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their mean test scores
    # Retrieve the results directory of cross-validation iterations
    results = grid_search.cv_results_
    # Iterate through each parameter trial setup to save statistics
    for i in range(len(results["params"])):
        # Access the current trial parameter combinations
        param_set = results["params"][i]
        # Access the average validation score of the trial
        mean_score = results["mean_test_score"][i]
        # Access the standard deviation score of the trial
        std_score = results["std_test_score"][i]

        # Log each combination as a separate MLflow run
        with mlflow.start_run(nested=True):
            # Write the current parameters to the nested MLflow run
            mlflow.log_params(param_set)
            # Write the average cross-validated performance metric
            mlflow.log_metric("mean_test_score", mean_score)
            # Write the standard deviation metric for score spread assessment
            mlflow.log_metric("std_test_score", std_score)

    # Log best parameters separately in main run
    # Log the optimized hyperparameters under the parent MLflow tracking run
    mlflow.log_params(grid_search.best_params_)

    # Store and evaluate the best model
    # Retrieve the candidate model exhibiting the best search results
    best_model = grid_search.best_estimator_
    # Output the optimized hyperparameter map to the log stream
    print("Best params:", grid_search.best_params_)

    #Setting Classification Threshold
    classification_threshold = 0.50

    # Predict failure class likelihoods on the training set
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    # Set class boundaries using the custom classification threshold
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    # Predict failure class likelihoods on the validation set
    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    # Apply threshold filtering to determine predicted labels
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    # Generate a comprehensive diagnostic dictionary of training metrics
    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    # Generate a comprehensive diagnostic dictionary of test metrics
    test_report = classification_report(ytest, y_pred_test, output_dict=True)
    # Output the clear text classification evaluation to console
    print(classification_report(ytest, y_pred_test))

    # Log the metrics for the best model
    # Submit final performance dimensions to MLflow metrics database
    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"]
    })

    # Save next to app.py so the Streamlit app can load it directly, and log
    # it as an MLflow artifact for traceability
    model_path = "maintenance_project/deployment/best_production_model.joblib"
    # Serialize and export the model structure onto disk
    joblib.dump(best_model, model_path)
    # Register the model archive inside the MLflow experiment storage system
    mlflow.log_artifact(model_path, artifact_path="model")
    # Notify the operator of successful export and directory path location
    print(f"Model saved to {model_path}")
