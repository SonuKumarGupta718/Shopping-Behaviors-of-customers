"""
Created on Thu Dec 09 2025

@author: sonun
"""

#importing module
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import joblib


data = pd.read_csv(r"C:\Users\sonun\Favorites\Downloads\shopping_behavior_updated.csv")

print(data.info())
print(data.describe(include='all').T)
print("\nMissing Values:\n", data.isnull().sum())

#### Data Cleaning
data.drop_duplicates(inplace=True)

num_cols = ["Age", "Purchase Amount (USD)", "Review Rating", "Previous Purchases"]
for col in num_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')
    data[col].fillna(data[col].mean(), inplace=True)

cat_cols = data.select_dtypes(include='object').columns
for col in cat_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)


##### Outlier Detection
print("\nOutlier Detection using IQR Method")

for col in num_cols:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    before = data.shape[0]
    data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
    after = data.shape[0]

    print(f"{col}: Removed {before - after} outliers")

print("Shape after outlier removal:", data.shape)

#### Features
data['PromoUsed'] = data['Promo Code Used'].map({'Yes':1, 'No':0})
data['HasDiscount'] = data['Discount Applied'].map({'Yes':1, 'No':0})

### Targeting Column
TARGET = "Category"
y = data[TARGET]
X = data.drop(columns=['Customer ID', TARGET])

##### Encoding and Scaling
X = pd.get_dummies(X, drop_first=True)

scaler = MinMaxScaler()
X[:] = scaler.fit_transform(X)

#### Train Test Splitt
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

###### 5 visualisations

### visualization 1: Category Distribution
plt.figure(figsize=(7,4))
sns.countplot(y=data['Category'])
plt.title("Distribution of Product Categories")
plt.show()

# Visualization 2: Age vs Purchase Amount
# create age groups
data['AgeGroup'] = pd.cut(
    data['Age'],
    bins=[18,25,35,45,55,65,75],
    labels=['18–25','26–35','36–45','46–55','56–65','65+']
)

plt.figure(figsize=(8,4))
sns.barplot(
    x='AgeGroup',
    y='Purchase Amount (USD)',
    data=data,
    estimator=np.mean
)
plt.title("Average Purchase Amount by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Average Purchase Amount (USD)")
plt.show()


#### Visualization 3: Purchase Amount Distribution
plt.figure(figsize=(7,4))
sns.histplot(data['Purchase Amount (USD)'], bins=30, kde=True)
plt.title("Distribution of Purchase Amount")
plt.show()

##### Visualization 4: Category vs Average Rating
plt.figure(figsize=(7,4))
sns.barplot(x='Category', y='Review Rating', data=data)
plt.title("Average Review Rating by Category")
plt.show()

#### Visualization 5: Purchase Amount by Category (Boxplot)
plt.figure(figsize=(7,4))
sns.boxplot(x='Category', y='Purchase Amount (USD)', data=data)
plt.title("Purchase Amount by Category")
plt.show()

total_purchase_amount = data['Purchase Amount (USD)'].sum()
print(f"Total Purchase Amount (USD): ${total_purchase_amount:,.2f}")

category_total = data.groupby('Category')['Purchase Amount (USD)'].sum()
print("\nTotal Purchase Amount by Category:\n")
print(category_total)

plt.figure(figsize=(7,4))
category_total.plot(kind='bar')
plt.title("Total Purchase Amount by Category")
plt.xlabel("Category")
plt.ylabel("Total Purchase Amount (USD)")
plt.show()

shipping_counts = data['Shipping Type'].value_counts()
print("Number of purchases by Shipping Type:\n")
print(shipping_counts)

purchase_frequency = data['Frequency of Purchases'].value_counts()
print("Frequency of Purchases:\n")
print(purchase_frequency)

### Different Different Models

# Knn
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
pred_knn = knn.predict(X_test)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

# Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
pred_nb = nb.predict(X_test)

#### MOdel Evaluations
models = {
    "KNN": pred_knn,
    "Decision Tree": pred_dt,
    "Naive Bayes": pred_nb
}

print("\nMODEL PERFORMANCE:")
for name, pred in models.items():
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

# Confusion Matrix 
ConfusionMatrixDisplay(confusion_matrix(y_test, pred_dt)).plot(cmap='Blues')
plt.title("Decision Tree Confusion Matrix")
plt.show()

# Decision Tree Visualization
plt.figure(figsize=(14,6))
plot_tree(dt, max_depth=3, filled=True,
          feature_names=X.columns,
          class_names=dt.classes_)
plt.show()

##### SHowing Best Model
acc_scores = {
    "KNN": accuracy_score(y_test, pred_knn),
    "Decision Tree": accuracy_score(y_test, pred_dt),
    "Naive Bayes": accuracy_score(y_test, pred_nb)
}

best_model_name = max(acc_scores, key=acc_scores.get)
print("\nBest Model:", best_model_name)

