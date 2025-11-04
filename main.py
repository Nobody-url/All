import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Define Features (X) and Target (y) for Regression
# Target (y) is 'TotalSpend'
y = df['TotalSpend']
# Features (X) are all columns we'll use to predict
X = df[['Age', 'Income', 'Gender', 'LoyaltyMember']]

print("--- Original Features (X) ---")
print(X.head())

# 3. Handle Missing Data (Imputation)
# This is a template. Our sample file has no missing data,
# but this is how you would do it.
# We fill missing numbers with the mean and missing text with the mode.
num_imputer = SimpleImputer(strategy='mean')
cat_imputer = SimpleImputer(strategy='most_frequent')

# Apply imputation
X['Age'] = num_imputer.fit_transform(X[['Age']])
X['Income'] = num_imputer.fit_transform(X[['Income']])
X['Gender'] = cat_imputer.fit_transform(X[['Gender']])
X['LoyaltyMember'] = cat_imputer.fit_transform(X[['LoyaltyMember']])

# 4. Split Data into Training and Test Sets
# We must split BEFORE scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Preprocessing using ColumnTransformer
# This is the modern way to handle mixed data (numbers + text)

# Define which columns are which
numerical_features = ['Age', 'Income']
categorical_features = ['Gender', 'LoyaltyMember']

# Create transformers
# StandardScaler scales numbers (like Age, Income)
# OneHotEncoder converts text to 0s and 1s (like Gender)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features)
    ])

# Apply the transformers
# .fit_transform() learns from and transforms the training data
X_train_processed = preprocessor.fit_transform(X_train)
# .transform() only transforms the test data using what it learned
X_test_processed = preprocessor.transform(X_test)

print("\n--- Processed Training Data (Head) ---")
# The output is a NumPy array
print(X_train_processed[:5])

print("\n--- PREPROCESSING COMPLETE ---")


import pandas as pd

# 1. Load Data
df = pd.read_csv('model_data.csv')

print("--- 2a. View First 5 Rows (Head) ---")
print(df.head())
print("\n")

print("--- 2b. Data Shape (Rows, Columns) ---")
print(df.shape)
print("\n")

print("--- 2c. Column Names and Data Types (Info) ---")
print(df.info())
print("\n")

print("--- 3a. Numerical Statistics (Describe) ---")
# Summarizes only numerical columns
print(df.describe())
print("\n")

print("--- 3b. Categorical Statistics (Value Counts) ---")
# Loop through all text (object) columns and get their counts
for col in df.select_dtypes(include='object').columns:
    print(f"--- '{col}' Counts ---")
    print(df[col].value_counts())
    print("\n")

print("--- 4. Check for Missing (Null) Values ---")
print(df.isnull().sum())
print("\n")

print("--- 5. Correlation Matrix (Numerical) ---")
# Shows how numerical columns relate to each other
print(df.corr(numeric_only=True))
print("\n")

print("--- EDA Complete ---")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Data
df = pd.read_csv('model_data.csv')
print("--- Data Loaded ---")

# --- Plot 1: Histogram (for a numerical column) ---
# Shows the distribution of 'Age'
print("--- Plotting Histogram for Age ---")
df['Age'].plot(kind='hist', title='Age Distribution', bins=15)
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show() # Displays the plot

# --- Plot 2: Bar Chart (for a categorical column) ---
# Shows the counts for 'Purchase'
print("--- Plotting Bar Chart for Purchase ---")
df['Purchase'].value_counts().plot(kind='bar', title='Purchase Counts')
plt.xlabel('Purchased')
plt.ylabel('Count')
plt.xticks(rotation=0) # Keeps labels horizontal
plt.show()

# --- Plot 3: Scatter Plot (numerical vs. numerical) ---
# Shows the relationship between 'Age' and 'Income'
print("--- Plotting Scatter Plot: Age vs. Income ---")
df.plot(kind='scatter', x='Age', y='Income', title='Age vs. Income')
plt.show()

# --- Plot 4: Correlation Heatmap ---
# Shows how all numerical columns relate to each other
print("--- Plotting Correlation Heatmap ---")
corr_matrix = df.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

print("--- Visualization Complete ---")


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.compose import ColumnTransformer

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Define Features (X) and Target (y)
y = df['Purchase']
X = df[['Age', 'Income', 'Gender', 'LoyaltyMember']]

# 3. Preprocessing
# A) Encode Target (y): 'No' -> 0, 'Yes' -> 1
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# B) Encode Features (X)
# We must one-hot encode the text columns
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), ['Gender', 'LoyaltyMember'])
    ],
    remainder='passthrough' # Keep 'Age' and 'Income' as is
)
X_processed = preprocessor.fit_transform(X)

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(X_processed, y_encoded, test_size=0.2, random_state=42)

# 5. Create and Train the Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

print("--- Decision Tree Model Trained ---")

# 6. Make Predictions
y_pred = model.predict(X_test)

# 7. Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(cm)


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.compose import ColumnTransformer

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Define Features (X) and Target (y)
y = df['Purchase']
X = df[['Age', 'Income', 'Gender', 'LoyaltyMember']]

# 3. Preprocessing
# A) Encode Target (y): 'No' -> 0, 'Yes' -> 1
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# B) Encode Features (X)
# GaussianNB can handle continuous numbers (Age, Income)
# but we must one-hot encode text.
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), ['Gender', 'LoyaltyMember'])
    ],
    remainder='passthrough' # Keep 'Age' and 'Income'
)
# .toarray() is needed to make it dense for GaussianNB
X_processed = preprocessor.fit_transform(X).toarray() 

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(X_processed, y_encoded, test_size=0.2, random_state=42)

# 5. Create and Train the Model
model = GaussianNB()
model.fit(X_train, y_train)

print("--- Gaussian Naive Bayes Model Trained ---")

# 6. Make Predictions
y_pred = model.predict(X_test)

# 7. Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(cm)


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.compose import ColumnTransformer

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Define Features (X) and Target (y)
y = df['TotalSpend']
X = df[['Age', 'Income', 'Gender', 'LoyaltyMember']]

# 3. Preprocessing
# Define transformers for numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Age', 'Income']),
        ('cat', OneHotEncoder(), ['Gender', 'LoyaltyMember'])
    ])

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Apply Preprocessing
# Fit on X_train, transform both
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 6. Create and Train the Model
model = LinearRegression()
model.fit(X_train_processed, y_train)

print("--- Linear Regression Model Trained ---")

# 7. Make Predictions
y_pred = model.predict(X_test_processed)

# 8. Evaluate the Model
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"R-squared (R2): {r2:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import numpy as np

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Select Features for Clustering
# We only use numerical features
X = df[['Age', 'Income']]

# 3. Preprocessing: Scaling
# Scaling is CRITICAL for DBSCAN
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Create and Train the Model
# eps = The max distance between two samples to be in the same neighborhood
# min_samples = The number of samples in a neighborhood to be a core point
model = DBSCAN(eps=0.5, min_samples=5)
model.fit(X_scaled)

# 5. Show Results
labels = model.labels_
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print("--- DBSCAN Clustering Results ---")
print(f"Estimated number of clusters: {n_clusters}")
print(f"Estimated number of noise points: {n_noise}")
print("Cluster labels (first 20):")
print(labels[:20])


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Select Features for Clustering
X = df[['Age', 'Income']]

# 3. Preprocessing: Scaling
# Scaling is CRITICAL for K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Create and Train the Model
# We choose 'k' (n_clusters) to be 4 as an example
model = KMeans(n_clusters=4, random_state=42, n_init=10)
model.fit(X_scaled)

# 5. Show Results
labels = model.labels_
centers = model.cluster_centers_

print("--- K-Means Clustering Results (k=4) ---")
print("Cluster labels (first 20):")
print(labels[:20])
print("\nCluster Centers (scaled):")
print(centers)


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Select Features for Clustering
X = df[['Age', 'Income']]

# 3. Preprocessing: Scaling
# Scaling is very important for distance-based clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Create and Train the Model
# We choose n_clusters to be 4 as an example
model = AgglomerativeClustering(n_clusters=4)
model.fit(X_scaled)

# 5. Show Results
labels = model.labels_

print("--- Agglomerative Clustering Results (k=4) ---")
print("Cluster labels (first 20):")
print(labels[:20])


import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 1. Load Data
df = pd.read_csv('model_data.csv')

# 2. Preprocess Data for Apriori
# We only need the 'Items_Bought' column
# It needs to be converted into a list of lists
transactions = df['Items_Bought'].apply(lambda x: x.split(',')).tolist()

print("--- Transactions (first 5) ---")
print(transactions[:5])

# 3. One-Hot Encode the Transactions
# Convert list of items into a True/False matrix
te = TransactionEncoder()
te_ary = te.fit_transform(transactions)
df_trans = pd.DataFrame(te_ary, columns=te.columns_)

print("\n--- One-Hot Encoded Matrix (Head) ---")
print(df_trans.head())

# 4. Run Apriori
# Find itemsets with at least 20% support (min_support=0.2)
frequent_itemsets = apriori(df_trans, min_support=0.2, use_colnames=True)

print("\n--- Frequent Itemsets ---")
print(frequent_itemsets)

# 5. Find Association Rules
# Find rules with a confidence of at least 0.7 (70%)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)

# Show only the most useful columns
rules_to_show = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

print("\n--- Association Rules ---")
print(rules_to_show)

