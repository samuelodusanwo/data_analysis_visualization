# ==============================================================================
# Objective: Load, analyze, and visualize a dataset using pandas and matplotlib.
# ==============================================================================

# --- Import necessary libraries ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set a clean plotting style for better visuals
plt.style.use('seaborn-v0_8-whitegrid')

# ==============================================================================
# Task 1: Load and Explore the Dataset
# ==============================================================================
print("--- Task 1: Load and Explore the Dataset ---")

# Use a try-except block for robust file handling, even though we are loading
# a built-in dataset to demonstrate the concept.
try:
    # Load the Iris dataset from scikit-learn
    iris_data = load_iris()

    # Create a pandas DataFrame from the dataset
    # We'll use the feature names for column headers
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)

    # Add the target species names to the DataFrame
    df['species'] = iris_data.target_names[iris_data.target]

    print("Dataset loaded successfully.")

except FileNotFoundError:
    print("Error: The dataset file was not found. Please check the file path.")
    # Exit the script if the file is not found
    exit()

# Display the first few rows of the dataset to inspect the data
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Explore the structure of the dataset
print("\nDataset Info (Data types and missing values):")
df.info()

# The Iris dataset does not contain missing values.
# If it did, you would handle them here, for example:
#
# # Option 1: Drop rows with any missing values
# df.dropna(inplace=True)
#
# # Option 2: Fill missing values with the mean of the column
# df['sepal length (cm)'].fillna(df['sepal length (cm)'].mean(), inplace=True)
#
print("\n--- Missing values have been handled (none found in this dataset). ---")


# ==============================================================================
# Task 2: Basic Data Analysis
# ==============================================================================
print("\n--- Task 2: Basic Data Analysis ---")

# Compute the basic statistics of the numerical columns
print("\nBasic statistics of numerical columns:")
print(df.describe())

# Group the data by species and compute the mean for each numerical column
print("\nMean of numerical columns grouped by species:")
species_mean = df.groupby('species').mean(numeric_only=True)
print(species_mean)

# Identify patterns and interesting findings
print("\n--- Findings from Analysis ---")
print("1. Setosa has the smallest sepal and petal lengths and widths.")
print("2. Virginica has the largest sepal and petal lengths and widths on average.")
print("3. Versicolor's measurements are consistently between Setosa and Virginica.")
print("4. Sepal length and petal length seem to have a strong positive correlation within each species.")


# ==============================================================================
# Task 3: Data Visualization
# ==============================================================================
print("\n--- Task 3: Data Visualization ---")
print("Generating plots...")

# Create a figure to hold all our plots
plt.figure(figsize=(15, 10))

# --- Plot 1: Bar Chart (Comparison across categories) ---
plt.subplot(2, 2, 1) # Create a 2x2 grid of plots, and select the first one
species_mean['petal length (cm)'].plot(kind='bar', color=['skyblue', 'salmon', 'lightgreen'])
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.xticks(rotation=0) # Keep labels horizontal
plt.tight_layout() # Adjust subplot params so that subplots are nicely fit

# --- Plot 2: Histogram (Distribution of a numerical column) ---
plt.subplot(2, 2, 2) # Select the second plot in the grid
sns.histplot(df['sepal width (cm)'], bins=10, kde=True, color='skyblue')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()

# --- Plot 3: Scatter Plot (Relationship between two numerical columns) ---
plt.subplot(2, 2, 3) # Select the third plot in the grid
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()

# --- Plot 4: Line Chart (Trend over a sequence) ---
# We'll use the index of the DataFrame as a proxy for time
plt.subplot(2, 2, 4) # Select the fourth plot in the grid
df['sepal length (cm)'].plot(kind='line', color='purple')
plt.title('Sepal Length Trend over Observation Index')
plt.xlabel('Observation Index')
plt.ylabel('Sepal Length (cm)')
plt.tight_layout()

# Display all the generated plots
plt.show()

print("\n--- All tasks completed successfully. ---")
