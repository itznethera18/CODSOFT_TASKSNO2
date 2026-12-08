import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#READING DATA FILE
data=pd.read_csv('task 2/IMDb Movies India.csv',encoding='latin-1')
print(data.head())
print(data.shape)
print(data.columns)
print(data.info())

#CHECKING MISSING VALUES
print("MISSING VALUES:")
print(data.isnull().sum())

#CHECKING FOR DUPLICATE VALUES
print("DUPLICATE VALUES:")
print(data.duplicated().sum())

print("STATISTICAL SUMMARY:")
print(data.describe())

#DATA CLEANING
data=data.drop_duplicates()  # Dropping duplicate rows
data=data.dropna(subset=['Rating']) #remove rows with missing 'Rating' values
data=data.reset_index(drop=True)  # Resetting index after dropping rows
print("DATA AFTER CLEANING:")
print(data.shape)
print("MISSING VALUES AFTER CLEANING:")
print(data.isnull().sum())

# Graph 1: Movie Rating Distribution

plt.figure(figsize=(8, 5))

sns.histplot(data['Rating'], bins=20, kde=True)

plt.title("Distribution of Movie Ratings")
plt.xlabel("Movie Rating")
plt.ylabel("Number of Movies")

plt.tight_layout()
plt.savefig("rating_distribution.png")
plt.show()
plt.close()


# Graph 2: Movie Rating Boxplot

plt.figure(figsize=(8, 4))

sns.boxplot(x=data['Rating'])

plt.title("Boxplot of Movie Ratings")
plt.xlabel("Movie Rating")

plt.tight_layout()
plt.savefig("rating_boxplot.png")
plt.show()
plt.close()

# Graph 3: Top 10 Movie Genres

genre_counts = data['Genre'].dropna().str.split(',').explode().str.strip()

top_genres = genre_counts.value_counts().head(10)

plt.figure(figsize=(10, 6))

sns.barplot(x=top_genres.values, y=top_genres.index)

plt.title("Top 10 Most Common Movie Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")

plt.tight_layout()
plt.savefig("top_genres.png")
plt.show()
plt.close()

# Graph 4: Average Rating by Genre

genre_data = data[['Genre', 'Rating']].dropna().copy()

genre_data['Genre'] = genre_data['Genre'].str.split(',')

genre_data = genre_data.explode('Genre')

genre_data['Genre'] = genre_data['Genre'].str.strip()

genre_ratings = genre_data.groupby('Genre')['Rating'].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 6))

sns.barplot(x=genre_ratings.values, y=genre_ratings.index)

plt.title("Average Movie Rating by Genre")
plt.xlabel("Average Rating")
plt.ylabel("Genre")

plt.tight_layout()
plt.savefig("genre_ratings.png")
plt.show()
plt.close()

# Convert Votes into numerical values
data['Votes'] = data['Votes'].str.replace(',', '', regex=False)

data['Votes'] = pd.to_numeric(data['Votes'], errors='coerce')


# Graph 5: Votes vs Movie Ratings

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=data,
    x='Votes',
    y='Rating',
    alpha=0.5
)

plt.title("Relationship Between Movie Votes and Ratings")
plt.xlabel("Number of Votes")
plt.ylabel("Movie Rating")

plt.tight_layout()
plt.savefig("votes_vs_ratings.png")
plt.show()
plt.close()

# Convert Year into numerical values
data['Year'] = data['Year'].str.extract(r'(\d{4})')

data['Year'] = pd.to_numeric(data['Year'], errors='coerce')


# Calculate average rating by year
year_ratings = data.groupby('Year')['Rating'].mean()

plt.figure(figsize=(12, 5))

sns.lineplot(x=year_ratings.index, y=year_ratings.values)

plt.title("Average Movie Rating Over the Years")
plt.xlabel("Release Year")
plt.ylabel("Average Rating")

plt.tight_layout()
plt.savefig("ratings_by_year.png")
plt.show()
plt.close()

# Convert Duration into numerical values
data['Duration'] = data['Duration'].str.replace(
    ' min', '', regex=False
)

data['Duration'] = pd.to_numeric(
    data['Duration'], errors='coerce'
)



# Check missing values
print("\nMissing Values After Handling:")
print(data.isnull().sum())

#MACHINE LEARNING MODEL
from sklearn.model_selection import train_test_split

# Select features
X = data[['Year', 'Duration', 'Genre', 'Votes',
          'Director', 'Actor 1', 'Actor 2', 'Actor 3']]

# Select target
y = data['Rating']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# FEATURE PREPROCESSING

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Numerical features
numeric_features = ['Year', 'Duration', 'Votes']

# Categorical features
categorical_features = [
    'Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3'
]

# Numerical preprocessing
numeric_transformer = SimpleImputer(strategy='median')

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        min_frequency=5
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created successfully!")


# RANDOM FOREST REGRESSION MODEL

from sklearn.ensemble import RandomForestRegressor

# Create the complete model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Train the model
print("\nTraining the model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")


# MODEL EVALUATION

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Display results
print("\nMODEL PERFORMANCE:")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)


# TRY EXTRA TREES REGRESSION

from sklearn.ensemble import ExtraTreesRegressor

extra_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Extra Trees Model...")

extra_model.fit(X_train, y_train)

# Predictions
extra_pred = extra_model.predict(X_test)

# Evaluation
extra_mae = mean_absolute_error(y_test, extra_pred)
extra_mse = mean_squared_error(y_test, extra_pred)
extra_rmse = np.sqrt(extra_mse)
extra_r2 = r2_score(y_test, extra_pred)

print("\nEXTRA TREES MODEL PERFORMANCE:")
print("MAE:", extra_mae)
print("MSE:", extra_mse)
print("RMSE:", extra_rmse)
print("R2 Score:", extra_r2)


# ACTUAL VS PREDICTED RATINGS

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.plot(
    [1, 10],
    [1, 10],
    linestyle='--'
)

plt.title("Actual vs Predicted Movie Ratings")
plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()
plt.close()
