import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set style for better looking plots
plt.style.use('default')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("Task 1: Load and Explore the Dataset")
print("=" * 50)

# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("First few rows of the dataset:")
print(df.head())
print("\n")

# Explore the structure of the dataset
print("Dataset information:")
print(df.info())
print("\n")

print("Data types:")
print(df.dtypes)
print("\n")

print("Checking for missing values:")
print(df.isnull().sum())
print("\n")

# Since there are no missing values in this dataset, we don't need to clean it
# But for demonstration, if there were missing values, we might do:
# df = df.dropna()  # or df.fillna(method='ffill')

# Task 2: Basic Data Analysis
print("Task 2: Basic Data Analysis")
print("=" * 50)

# Basic statistics
print("Basic statistics of numerical columns:")
print(df.describe())
print("\n")

# Group by species and compute mean of numerical columns
print("Mean values by species:")
grouped = df.groupby('species').mean()
print(grouped)
print("\n")

# Additional interesting findings
print("Additional insights:")
print("1. Setosa has the smallest petal dimensions but largest sepal width")
print("2. Virginica has the largest petal length and width")
print("3. Versicolor is in between for most measurements")
print("\n")

# Task 3: Data Visualization
print("Task 3: Data Visualization")
print("=" * 50)

# Create a figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart (using index as pseudo-time)
df['sepal length (cm)'].plot(ax=axes[0, 0], color='teal')
axes[0, 0].set_title('Trend of Sepal Length (Pseudo-Time Series)')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Sepal Length (cm)')

# 2. Bar chart (average sepal length by species)
species_means = df.groupby('species')['sepal length (cm)'].mean()
species_means.plot(kind='bar', ax=axes[0, 1], color=['skyblue', 'lightcoral', 'lightgreen'])
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Average Sepal Length (cm)')
axes[0, 1].tick_params(axis='x', rotation=45)

# 3. Histogram (distribution of petal length)
df['petal length (cm)'].plot(kind='hist', bins=15, ax=axes[1, 0], color='purple', alpha=0.7)
axes[1, 0].set_title('Distribution of Petal Length')
axes[1, 0].set_xlabel('Petal Length (cm)')
axes[1, 0].set_ylabel('Frequency')

# 4. Scatter plot (sepal length vs petal length, colored by species)
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    subset = df[df['species'] == species]
    axes[1, 1].scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                       c=color, label=species, alpha=0.7)
axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Additional visualizations to demonstrate more capabilities
print("Additional Visualizations")
print("=" * 50)

# Create a boxplot to show distribution of features by species
plt.figure(figsize=(12, 8))
df.boxplot(by='species', layout=(2, 2), figsize=(12, 8))
plt.suptitle('Feature Distributions by Species')
plt.tight_layout()
plt.show()

# Create a correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Iris Features')
plt.tight_layout()
plt.show()

# Print some conclusions
print("\nKey Findings:")
print("1. Setosa flowers are clearly distinct from the other two species")
print("2. There's a strong positive correlation between petal length and petal width")
print("3. Virginica has the largest flowers on average")
print("4. Versicolor and Virginica have some overlap in measurements")