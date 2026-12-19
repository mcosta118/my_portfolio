Split Test

import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('/datasets/train_data_houses.csv')

features = df.drop(['last_price'], axis=1)
target = df['last_price']

# Split the data
features_train, features_test, target_train, target_test = train_test_split(features, target, test_size=0.2, random_state=42)

print("Training set size:", features_train.shape[0])
print("Test set size:", features_test.shape[0])
print("Training features shape:", features_train.shape)
print("Test features shape:", features_test.shape)

Linear Regression models with multiple variables 4D to 1000D or more dimensions.
Mean Squared Error (MSE) – It's the average of the square difference from the error calculated from the predicted and actual price. 
Mean Absolute Error (MAE) – Uses absolute values instead of squaring
Root Mean Squared Error (RMSE) – Square root of MSE

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(features_train, target_train)      #for training

predictions = model.predict(features_test)   #for making predictions

from sklearn.metrics import mean_squared_error

mse = mean_squared_error(target_test, predictions)

import numpy as np

rmse = np.sqrt(mse)

What Makes a Good Model?
After training, you'll have a model that can predict house prices. But how do you know if it's any good?

Low Mean Squared Error
Your model's predictions should be close to actual prices
Lower MSE means better performance
You can compare different models objectively
Reasonable Coefficients
Positive coefficients for desirable features (larger area = higher price)
Negative coefficients for undesirable features (farther from the city center = lower price)
Coefficient magnitudes that make business sense
Good Test Performance
The model should perform well on apartments it has never seen
Similar performance on training and test sets indicates good generalization
Large performance gaps suggest overfitting.

########### Random Forest, Support Vector Machines, or Neural Networks ######### Other algorithms to train models



Decision Trees
Which questions to ask
In what order to ask them
What price to predict for each final category
"If I divide my training data this way, how much does it reduce the prediction errors?"

Find question that creates PURER groups 
Purity in Machine Learning – measures how homogeneous a group of data points is
How do we find questions based on purity?
Keep going until:
Perfect prediction: Every group is pure (all Yes or all No)
Too few examples: "I only have 1 day left - not worth splitting"
Deep enough: "I've asked 5 questions already - that's enough"
Not worth it: "The next question barely improves anything"

Information Gain:
It tells us how much better the data got after asking a question — in other words, how much clearer and less confusing the groups became.

from sklearn.tree import DecisionTreeRegressor

Random Forest
Independent Tree Training – Each tree learns something different about the data 
Hyperparameters
n_estimators: Number of trees in the forest (typical range: 50-500)
max_features: Number of features considered at each split (typically √total_features)
max_depth: Maximum depth of individual trees (controls individual tree complexity)
min_samples_split: Minimum samples needed to split a node

Logistic Regression – Sigmoid function (probability function that calculates values between 0 and 1)
Coefficient magnitude: Larger absolute values mean stronger influence
Negative coefficient: Higher feature values decrease diabetes probability
Positive coefficient: Higher feature values increase diabetes probability

Classification 
The four outcomes have specific names:

True Negative (TN): Actually healthy AND model says healthy
False Positive (FP): Actually healthy BUT model says sick (false alarm)
False Negative (FN): Actually sick BUT model says healthy (missed case)
True Positive (TP): Actually sick AND model says sick (correct detection)

Precision = True Positives ÷ (True Positives + False Positives)
Precision answers: "When my model says someone is sick, how often is that actually true?"
Recall = True Positives ÷ (True Positives + False Negatives) 
Recall answers: "Of all the people who are actually sick, how many does my model find?"

#Ask what does the results mean

F1 Score: The Best of Both Worlds
F1=2×(Precision×Recall)÷(Precision+Recall)
Understanding F1 Scores
90%+: Excellent model
80-90%: Good model
70-80%: Okay model
Below 70%: Needs work

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('/datasets/diabetes.csv')
features = df.drop(['Outcome'], axis=1)
target = df['Outcome']

features_train, features_test, target_train, target_test = train_test_split(
    features, target, test_size=0.2, random_state=42)

# Create a logistic regression model
model = LogisticRegression(random_state=42)

Key Parameters:

random_state=42: Ensures reproducible results by setting the random seed
max_iter=100: Maximum iterations for convergence (default is usually sufficient)
.fit(X_train, y_train): Train the model on training data
.predict(X_test): Make class predictions (returns 0 or 1)
.predict_proba(X_test): Get probability estimates for each class

# Classification Metrics Methods

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# Calculate metrics (assuming you have target_test and predictions)

accuracy = accuracy_score(target_test, predictions)
precision = precision_score(target_test, predictions)
recall = recall_score(target_test, predictions)
f1 = f1_score(target_test, predictions)
confusion_mat = confusion_matrix(target_test, predictions)

y_true: The actual target values (what really happened)
y_pred: Your model's predictions (what the model guessed)

confusion_matrix() – returns a 2D array showing prediction vs actual counts

from sklearn.tree import DecisionTreeClassifier

# Key hyperparameters to control overfitting

dt_classifier = DecisionTreeClassifier(
    max_depth=5,           # Limit tree depth
    min_samples_split=20,  # Minimum samples to split a node
    min_samples_leaf=10,   # Minimum samples in each leaf
    max_features='sqrt',   # Features to consider per split
    random_state=42
)

max_depth: Prevents trees from growing too deep and memorizing noise
min_samples_split/leaf: Ensures statistical significance in decisions
max_features: Adds randomness to reduce overfitting

from sklearn.ensemble import RandomForestClassifier

rf_classifier = RandomForestClassifier(
    n_estimators=100,      # Number of trees (more = better, but slower)
    max_depth=10,          # Individual tree depth
    min_samples_split=5,   # Tree splitting criteria
    max_features='sqrt',   # Features per tree (default for classification)
    bootstrap=True,        # Sample with replacement
    random_state=42
)

n_estimators: More trees generally improve performance until plateau
bootstrap: Controls whether trees see different data samples
max_features: 'sqrt' is typically optimal for classification tasks

# After training your model
rf_model.fit(X_train, y_train)

# Get feature importances
importances = rf_model.feature_importances_
feature_names = X_train.columns

# Create a readable summary
import pandas as pd
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print(feature_importance_df.head(10))

Automated Hyperparameter Tuning 

param_grid = {
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 10, 20],
    'n_estimators': [100, 200]
}

Random Search: Efficient Exploration
Bayesian Optimization: Learning from Experience
Libraries:
Optuna: Easy-to-use, production-ready Bayesian optimization
Hyperopt: Flexible framework with multiple optimization algorithms
Scikit-Optimize: Integrates seamlessly with scikit-learn


from sklearn.preprocessing import OrdinalEncoder
import pandas as pd

data = pd.read_csv('/datasets/travel_insurance_us.csv')
encoder = OrdinalEncoder()
columns_for_encoding = ["Agency", "Agency Type"]
two_categorical_features = data.loc[:, columns_for_encoding]
encoder.fit(two_categorical_features)
encoded_data = encoder.transform(two_categorical_features)
print(encoded_data)

from sklearn.preprocessing import OrdinalEncoder
import pandas as pd

data = pd.read_csv('/datasets/travel_insurance_us.csv')
encoder = OrdinalEncoder()
columns_for_encoding = ["Agency", "Agency Type"]
two_categorical_features = data.loc[:, columns_for_encoding]
encoder.fit(two_categorical_features)
encoded_data = encoder.fit_transform(two_categorical_features)
print(encoded_data)

Alternatively, we can call the fit_transform() method instead of calling fit() and transform() separately. 
It makes sense to use it when you want to transform the same data as you fit.

Accuracy for Decision Trees

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

data = pd.read_csv('/datasets/travel_insurance_us_preprocessed.csv')

target = data['Claim']
features = data.drop('Claim', axis=1)
features_train, features_valid, target_train, target_valid = train_test_split(
    features, target, test_size=0.25, random_state=12345
)

model = DecisionTreeClassifier(random_state=12345)

# Train the model
model.fit(features_train, target_train)

# Generate predictions on the validation set
predicted_valid = model.predict(features_valid)

# Calculate validation accuracy
accuracy_valid = accuracy_score(target_valid, predicted_valid)

# Print the accuracy
print(accuracy_valid)

Sanity Check 

# Calculate relative class frequencies
class_frequency = targets.value_counts(normalize=True)

# Print class frequencies
print(class_frequency)

# Visualize class distribution
class_frequency.plot(kind='bar')

# to make value_counts() work,
# we converted results to pd.Series
predicted_valid = pd.Series(model.predict(features_valid))

# Calculate relative frequencies of predicted classes
class_frequency = predicted_valid.value_counts(normalize=True)

# Print the frequencies
print(class_frequency)

# Visualize the predicted class distribution
class_frequency.plot(kind='bar')

# Create a constant model that always predicts class 0
target_pred_constant = pd.Series(0, index=target.index)

# Calculate and print accuracy
accuracy_constant = accuracy_score(target, target_pred_constant)
print(accuracy_constant)

________________________________________________________________________________________________________________________________________

# Count true positive (tp) cases // For True Negative (tn) use 0 instead of 1
tp = sum((predictions == 1) & (target == 1))

# Print the result
print(tp)

# Count false positive cases // For False Negative (fn) switch order of predictions and target 
fp = sum((predictions == 1) & (target == 0))

# Print the result
print(fp)

from sklearn.metrics import confusion_matrix

# Calculate the confusion matrix
matrix = confusion_matrix(target, predictions)

# Print the result
print(matrix)


from sklearn.metrics import recall_score

# Calculate recall
recall_valid = recall_score(target_valid, predicted_valid)

# Print the result
print(recall_valid)

from sklearn.metrics import precision_score, recall_score

# Calculate precision
precision = precision_score(target_valid, predicted_valid)

# Calculate recall
recall = recall_score(target_valid, predicted_valid)

# Calculate F1 score manually
f1 = 2 * precision * recall / (precision + recall)

from sklearn.metrics import f1_score

# Calculate F1-score
f1 = f1_score(target_valid, predicted_valid)

# Print the result
print(f1)



model = LogisticRegression(random_state=12345, solver='liblinear',class_weight='balanced')
model.fit(features_train, target_train)
predicted_valid = model.predict(features_valid)
print('F1:', f1_score(target_valid, predicted_valid))

Upsampling 

# Separate features by class
features_zeros = features_train[target_train == 0]
features_ones = features_train[target_train == 1]

# Separate targets by class
target_zeros = target_train[target_train == 0]
target_ones = target_train[target_train == 1]

def upsample(features, target, repeat):
    # Separate negative and positive observations
    features_zeros = features[target == 0]
    features_ones = features[target == 1]
    target_zeros = target[target == 0]
    target_ones = target[target == 1]

    # Duplicate and concatenate observations
    features_upsampled = pd.concat(
        [features_zeros] + [features_ones] * repeat
    )
    target_upsampled = pd.concat(
        [target_zeros] + [target_ones] * repeat
    )

    # Shuffle features and targets together
    features_upsampled, target_upsampled = shuffle(
        features_upsampled, target_upsampled, random_state=12345
    )

    return features_upsampled, target_upsampled

# Initialize the model
model = LogisticRegression(random_state=12345, solver='liblinear')

# Train using the upsampled data
model.fit(features_upsampled, target_upsampled)

# Generate validation predictions
predicted_valid = model.predict(features_valid)


Down Sampling 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

data = pd.read_csv('/datasets/travel_insurance_us_preprocessed.csv')

target = data['Claim']
features = data.drop('Claim', axis=1)
features_train, features_valid, target_train, target_valid = train_test_split(
    features, target, test_size=0.25, random_state=12345
)

def downsample(features, target, fraction):
    features_zeros = features[target == 0]
    features_ones = features[target == 1]
    target_zeros = target[target == 0]
    target_ones = target[target == 1]

    features_downsampled = pd.concat([features_zeros.sample(frac=fraction, random_state=12345),features_ones])

    target_downsampled = pd.concat([target_zeros.sample(frac=fraction,random_state=12345),target_ones])

    features_downsampled, target_downsampled = shuffle(features_downsampled, target_downsampled, random_state=12345)

    return features_downsampled, target_downsampled


features_downsampled, target_downsampled = downsample(
    features_train, target_train, 0.1
)

print(features_downsampled.shape)
print(target_downsampled.shape)

# Initialize the model
model = LogisticRegression(random_state=12345, solver='liblinear')

# Train using downsampled data
model.fit(features_downsampled, target_downsampled)

# Generate validation predictions
predicted_valid = model.predict(features_valid)

for threshold in np.arange(0, 0.3, 0.02):
    predicted_valid = probabilities_one_valid > threshold
    precision = precision_score(target_valid, predicted_valid)
    recall = recall_score(target_valid, predicted_valid)
    print('Threshold = {:.2f} | Precision = {:.3f}, Recall = {:.3f}'.format(threshold, precision, recall))

ROC Curves

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

data = pd.read_csv('/datasets/travel_insurance_us_preprocessed.csv')

target = data['Claim']
features = data.drop('Claim', axis=1)
features_train, features_valid, target_train, target_valid = train_test_split(
    features, target, test_size=0.25, random_state=12345
)

model = LogisticRegression(random_state=12345, solver='liblinear')
model.fit(features_train, target_train)

probabilities_valid = model.predict_proba(features_valid)
probabilities_one_valid = probabilities_valid[:, 1]

# Calculate ROC curve values
fpr, tpr, thresholds = roc_curve(target_valid, probabilities_one_valid)

plt.figure()

# Plot the ROC curve
plt.plot(fpr, tpr)

# ROC curve for random model
plt.plot([0, 1], [0, 1], linestyle='--')

# Set axis boundaries
plt.xlim([0, 1])
plt.ylim([0, 1])

# Name the axes
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

# Add the heading
plt.title('ROC curve')

plt.show()

from sklearn.metrics import roc_auc_score
auc_roc = roc_auc_score(target_valid, probabilities_one_valid)

Polynomials and Interaction Features

import pandas as pd
from sklearn.model_selection import train_test_split

# Load and prepare the travel insurance data
data = pd.read_csv('/datasets/travel_insurance_us.csv')

# Basic preprocessing - handle missing values and extract numerical features
train, valid = train_test_split(data, test_size=0.25, random_state=12345)
features_train = train.drop('Claim', axis=1)

# Extract numerical features for feature engineering
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
features_numerical = features_train[numerical_features].copy()

# Your task: Create interaction features
features_engineered = features_numerical.copy()

# Create Age × Duration interaction
features_engineered['Age_Duration'] =  (
    features_engineered['Age'] * features_engineered['Duration']
)

# Create Net Sales × Duration interaction
features_engineered['NetSales_Duration'] = (
    features_engineered['Net Sales'] * features_engineered['Duration']
)

print("Original features:", features_numerical.shape[1])
print("Engineered features:", features_engineered.shape[1])
print("\nNew feature columns:")
print(features_engineered.columns.tolist())
print("\nFirst 5 rows of engineered features:")
print(features_engineered.head())

import pandas as pd
from sklearn.model_selection import train_test_split

# Load and prepare data
data = pd.read_csv('/datasets/travel_insurance_us.csv')
train, valid = train_test_split(data, test_size=0.25, random_state=12345)
features_train = train.drop('Claim', axis=1)

# Extract numerical features
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
features_numerical = features_train[numerical_features].copy()

# Start with previous interaction features
features_engineered = features_numerical.copy()
features_engineered['Age_Duration'] = features_numerical['Age'] * features_numerical['Duration']
features_engineered['NetSales_Duration'] = features_numerical['Net Sales'] * features_numerical['Duration']

# Your task: Create ratio features
# Create Net Sales per Day (avoiding division by zero)
features_engineered['Sales_Per_Day'] = (
    features_numerical['Net Sales'] /
    features_numerical['Duration']
)

# Create Commission Rate (commission as percentage of net sales)
# Handle cases where Net Sales might be 0 or negative
features_engineered['Commission_Rate'] = (
    features_numerical['Commission (in value)'] /
    features_numerical['Net Sales']
)

print("Feature engineering complete!")
print("Total features:", features_engineered.shape[1])
print("\nFeature summary:")
print(features_engineered.describe())

________________________________________________________________________________________________________________________________________

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
import numpy as np

# Load and prepare data
data = pd.read_csv('/datasets/travel_insurance_us.csv')
train, valid = train_test_split(data, test_size=0.25, random_state=12345)
features_train = train.drop('Claim', axis=1)

# Extract numerical features and create polynomial features
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
features_numerical = features_train[numerical_features].copy()

# Create polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(features_numerical)
feature_names = poly.get_feature_names(numerical_features)
poly_df = pd.DataFrame(poly_features, columns=feature_names, index=features_numerical.index)

# Your task: Analyze the scale differences
print("FEATURE SCALE ANALYSIS")
print("=" * 50)

# Calculate and display statistics for each feature
feature_stats = poly_df.describe().T
feature_stats['range'] = feature_stats['max'] - feature_stats['min']

print(feature_stats[['min', 'max', 'range']].round(2))

# Identify the features with the largest and smallest ranges
max_range_feature = feature_stats['range'].idxmax()
min_range_feature = feature_stats['range'].idxmin()


print(f"\nLargest range: {max_range_feature}")
print(f"Smallest range: {min_range_feature}")

print(f"\nScale difference ratio: {feature_stats['range'].max() / feature_stats['range'].min():.2f}:1")

_________________________________________________________________________________________________________________________________________

Standard Scaler 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import numpy as np

# Load and prepare data (same as previous task)
data = pd.read_csv('/datasets/travel_insurance_us.csv')
train, valid = train_test_split(data, test_size=0.25, random_state=12345)

features_train = train.drop('Claim', axis=1)
features_valid = valid.drop('Claim', axis=1)

# Create polynomial features for both train and validation sets
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
poly = PolynomialFeatures(degree=2, include_bias=False)

# Fit polynomial features on training data only
poly_train = poly.fit_transform(features_train[numerical_features])
poly_valid = poly.transform(features_valid[numerical_features])

feature_names = poly.get_feature_names(numerical_features)

# Your task: Apply StandardScaler properly
# Initialize StandardScaler
scaler = StandardScaler()

# Fit scaler on training data only
scaler.fit(poly_train)

# Transform both training and validation data
poly_train_scaled = scaler.transform(poly_train)
poly_valid_scaled = scaler.transform(poly_valid)

# Convert back to DataFrames for analysis
train_scaled_df = pd.DataFrame(poly_train_scaled, columns=feature_names)
valid_scaled_df = pd.DataFrame(poly_valid_scaled, columns=feature_names)

print("BEFORE SCALING:")
print("Training data statistics:")
print(pd.DataFrame(poly_train, columns=feature_names).describe().loc[['mean', 'std']].round(3))

print("\nAFTER SCALING:")
print("Training data statistics:")
print(train_scaled_df.describe().loc[['mean', 'std']].round(3))

print(f"\nValidation data (first feature) - Mean: {valid_scaled_df.iloc[:, 0].mean():.3f}, Std: {valid_scaled_df.iloc[:, 0].std():.3f}")



COMPARING STANDARD SCALING TO POLYNOMIAL FEATURES 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, MinMaxScaler
import numpy as np

# Load and prepare data
data = pd.read_csv('/datasets/travel_insurance_us.csv')
train, valid = train_test_split(data, test_size=0.25, random_state=12345)

# Use just the original numerical features for clearer comparison
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
X_train = train[numerical_features].copy()
X_valid = valid[numerical_features].copy()

# Your task: Compare StandardScaler vs MinMaxScaler
print("ORIGINAL DATA RANGES:")
print("Min values:", X_train.min().values)
print("Max values:", X_train.max().values)
print()

# Apply StandardScaler
standard_scaler = StandardScaler()
standard_scaler.fit(X_train)
X_train_standard = standard_scaler.transform(X_train)

# Apply MinMaxScaler
minmax_scaler = MinMaxScaler()
minmax_scaler.fit(X_train)
X_train_minmax = minmax_scaler.transform(X_train)

# Convert to DataFrames for analysis
standard_df = pd.DataFrame(X_train_standard, columns=numerical_features)
minmax_df = pd.DataFrame(X_train_minmax, columns=numerical_features)

print("STANDARDSCALER RESULTS:")
print("Means:", standard_df.mean().round(3).values)
print("Stds: ", standard_df.std().round(3).values)
print("Mins: ", standard_df.min().round(3).values)
print("Maxs: ", standard_df.max().round(3).values)
print()

print("MINMAXSCALER RESULTS:")
print("Means:", minmax_df.mean().round(3).values)
print("Stds: ", minmax_df.std().round(3).values)
print("Mins: ", minmax_df.min().round(3).values)
print("Maxs: ", minmax_df.max().round(3).values)

_________________________________________________________________________________________________________________________________

# Calculate correlations with target variable
correlations = X_train.corrwith(y_train)

Select Features Using Random Forest

# Train Random Forest
rf_model = RandomForestClassifier(random_state=12345)
rf_model.fit(X_train, y_train)

# Get feature importances
feature_importances = rf_model.feature_importances_

__________________________________________________________________________________________________________________________________
Compare Models with Different Feature SetsOhe

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np

# Load and prepare data
data = pd.read_csv('/datasets/travel_insurance_us.csv')
train, valid = train_test_split(data, test_size=0.25, random_state=12345)

# Prepare features and target for both train and validation
numerical_features = ['Duration', 'Net Sales', 'Commission (in value)', 'Age']
X_train = train[numerical_features].copy()
X_valid = valid[numerical_features].copy()
y_train = train['Claim'].copy()
y_valid = valid['Claim'].copy()

# Add simple interaction features to both sets
for df in [X_train, X_valid]:
    df['Age_Duration'] = df['Age'] * df['Duration']
    df['Age_Sales'] = df['Age'] * df['Net Sales']

# Train model with ALL features
print("TRAINING WITH ALL FEATURES:")
model_all = RandomForestClassifier(random_state=12345)
model_all.fit(X_train, y_train)

# Make predictions and calculate accuracy
pred_all = model_all.predict(X_valid)
accuracy_all = accuracy_score(y_valid, pred_all)
print("Number of features used: {}".format(X_train.shape[1]))
print("Validation accuracy: {:.4f}".format(accuracy_all))

# Your task: Train model with only top 3 features
# First, identify top 3 features using Random Forest importance
rf_selector = RandomForestClassifier(random_state=12345)
rf_selector.fit(X_train, y_train)
importances = rf_selector.feature_importances_

# Get top 3 feature names
importance_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': importances
}).sort_values('importance', ascending=False)

top_3_features = importance_df.head(3)['feature'].tolist()

# Train model with selected features only
print("\nTRAINING WITH TOP 3 FEATURES:")
X_train_selected = X_train[top_3_features]
X_valid_selected = X_valid[top_3_features]

model_selected = RandomForestClassifier(random_state=12345)
model_selected.fit(X_train_selected, y_train)

# Make predictions and calculate accuracy
pred_selected = model_selected.predict(X_valid_selected)
accuracy_selected = accuracy_score(y_valid, pred_selected)

print("Features used: {}".format(', '.join(top_3_features)))
print("Number of features used: {}".format(len(top_3_features)))
print("Validation accuracy: {:.4f}".format(accuracy_selected))

print("\nCOMPARISON:")
print("All features accuracy: {:.4f}".format(accuracy_all))
print("Top 3 features accuracy: {:.4f}".format(accuracy_selected))
