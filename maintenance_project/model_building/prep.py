# for data manipulation
import pandas as pd
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split

df = pd.read_csv("maintenance_project/data/engine_data.csv")
print("Dataset loaded successfully.")

# Define the target variable for the classification task
target = "Engine Condition"

# List of numerical features in the dataset
numeric_features = [
    "Engine rpm",           # The number of engine revolutions per minute (RPM).
    "Lub oil pressure",     # The pressure of the lubricating oil in the engine.
    "Fuel pressure",        # The pressure at which fuel is supplied to the engine.
    "Coolant pressure",     # The pressure of the engine coolant, affecting engine temperature regulation.
    "lub oil temp",         # The temperature of the lubricating oil, which impacts viscosity and engine performance.
    "Coolant temp"          # The temperature of the engine coolant
]


# Define predictor matrix (X) using selected numericfeatures
X = df[numeric_features]

# Define target variable
y = df[target]

# Split the dataset into training and test sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y,              # Predictors (X) and target variable (y)
    test_size=0.2,     # 20% of the data is reserved for testing
    random_state=42,   # Ensures reproducibility by setting a fixed random seed
    stratify=y,        # keeps the (imbalanced) churn ratio consistent across splits
)

#Saving train and test files
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
