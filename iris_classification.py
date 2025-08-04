# Iris Flower Classification using Decision Tree for Web Integration
# Includes all required visualizations and saves model with 4 inputs

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Step 1: Load dataset
df = pd.read_csv("iris.csv")
df.columns = df.columns.str.lower()

# Step 2: Drop extra columns like 'id' or 'unnamed'
if 'id' in df.columns:
    df = df.drop('id', axis=1)
if 'unnamed: 0' in df.columns:
    df = df.drop('unnamed: 0', axis=1)

# Step 3: Keep and rename required columns
required_columns = ['sepallengthcm', 'sepalwidthcm', 'petallengthcm', 'petalwidthcm', 'species']
df = df[[col for col in required_columns if col in df.columns]]
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

print("\n Columns used:", df.columns)
print("\n First 5 rows:\n", df.head())

# Step 4: Visualizations

#  Bar Chart &  Pie Chart
species_count = df['species'].value_counts()
plt.figure(figsize=(12, 5))

# Bar chart
plt.subplot(1, 2, 1)
sns.barplot(
    x=species_count.index,
    y=species_count.values,
    hue=species_count.index,     #  Explicitly set hue
    palette="Set2",
    legend=False                 #  Avoids duplicate legends
)

plt.title("Count of Each Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")

# Pie chart
plt.subplot(1, 2, 2)
plt.pie(species_count.values, labels=species_count.index, autopct='%1.1f%%',
        startangle=140, colors=sns.color_palette("Set2"))
plt.title("Species Distribution")

plt.tight_layout()
plt.show()

# Pairplot
sns.pairplot(df, hue='species', palette='Set2')
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.show()

# Step 5: Train-Test Split
X = df.drop('species', axis=1)
y = df['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train Decision Tree Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 7: Evaluate the Model
y_pred = model.predict(X_test)
print("\n Accuracy Score:", accuracy_score(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

#  Decision Tree Plot
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(18, 12))  #  Increase width and height
plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=10,               
    precision=2             
)
plt.title("Decision Tree Visualization", fontsize=12)
plt.tight_layout()
plt.show()

# Step 8: Save the Model
with open("iris_model.pkl", "wb") as f:
    pickle.dump(model, f)
    
#  Real-Time Prediction via Console
print("\n Real-Time Prediction")
try:
    sepal_length = float(input("Enter Sepal Length (cm): "))
    sepal_width = float(input("Enter Sepal Width (cm): "))
    petal_length = float(input("Enter Petal Length (cm): "))
    petal_width = float(input("Enter Petal Width (cm): "))



# Wrap input as a DataFrame with column names
    user_input_df = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                             columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])

    prediction = model.predict(user_input_df)[0]
    print(f"\n Predicted Iris Species: {prediction}")

except Exception as e:
    print(f" Error: {e}")    