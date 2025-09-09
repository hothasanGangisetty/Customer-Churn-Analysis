# Customer Churn Prediction using Machine Learning

This project predicts customer churn using a machine learning model. The project is implemented in a Jupyter Notebook (`Customer_Churn_Prediction_using_ML.ipynb`) and uses a dataset of customer information (`Customer-Churn.csv`).

## Project Structure

- `Customer_Churn_Prediction_using_ML.ipynb`: The Jupyter Notebook containing the code for data analysis, model training, and prediction.
- `Customer-Churn.csv`: The dataset used for training and testing the model.
- `encoders.pkl`: A file containing the saved label encoders for categorical features.
- `customer_churn_model.pkl`: The saved trained machine learning model.
- `README.md`: This file, providing an overview of the project.

## Notebook Explanation (Cell by Cell)

### 1. Importing Dependencies

- **Cell 2:** This cell imports all the necessary libraries for the project, including:
  - `numpy` and `pandas` for data manipulation.
  - `matplotlib` and `seaborn` for data visualization.
  - `sklearn` for machine learning tasks like preprocessing, model training, and evaluation.
  - `imblearn` to handle class imbalance.
  - `pickle` to save and load the trained model and encoders.

### 2. Data Loading and Understanding

- **Cell 4:** Loads the `Customer-Churn.csv` file into a pandas DataFrame.
- **Cell 5:** Displays the shape of the DataFrame (number of rows and columns).
- **Cell 6:** Shows the first 5 rows of the DataFrame to get a glimpse of the data.
- **Cell 7 & 8:** Sets an option to display all columns and shows the first 2 rows again.
- **Cell 9:** Provides a summary of the DataFrame, including data types and non-null values for each column.
- **Cell 10:** Drops the `customerID` column as it is not needed for model training.
- **Cell 11 & 12:** Displays the first 2 rows and the column names of the updated DataFrame.
- **Cell 13-15:** Prints the unique values in the `gender` and `SeniorCitizen` columns.
- **Cell 16:** Iterates through all the columns (except numerical ones) and prints their unique values.
- **Cell 17:** Checks for any missing (null) values in the DataFrame.
- **Cell 19 & 20:** Identifies and counts the rows where `TotalCharges` has a space " ".
- **Cell 21 & 22:** Replaces the spaces in `TotalCharges` with "0.0" and converts the column to a float data type.
- **Cell 23:** Displays the updated information of the DataFrame.
- **Cell 24:** Shows the distribution of the target variable `Churn`, revealing a class imbalance.

### 3. Exploratory Data Analysis (EDA)

- **Cell 27-30:** Displays the shape, columns, first 2 rows, and descriptive statistics of the DataFrame.
- **Cell 34-37:** Defines a function `plot_histogram` to visualize the distribution of numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) and then calls it for each of them.
- **Cell 39-42:** Defines a function `plot_boxplot` to create box plots for the numerical features to identify outliers and then calls it for each of them.
- **Cell 44:** Creates a correlation heatmap to visualize the relationships between the numerical features.
- **Cell 49:** Creates count plots for all categorical features to visualize their distribution.

### 4. Data Preprocessing

- **Cell 51:** Displays the first 3 rows of the DataFrame.
- **Cell 53-55:** Converts the `Churn` column from "Yes"/"No" to 1/0 and shows the first 3 rows and value counts of the updated column.
- **Cell 57-61:** Identifies the categorical columns, applies label encoding to convert them into numerical format, and saves the encoders to a file named `encoders.pkl`. It then displays the encoders, the first 5 rows of the fully encoded DataFrame, and its info.

### 5. Training and Test Data Split

- **Cell 63:** Separates the features (X) and the target variable (y).
- **Cell 64:** Splits the data into training and testing sets (80% for training, 20% for testing).
- **Cell 65 & 66:** Prints the shape and value counts of the training target variable.

### 6. Handling Class Imbalance (SMOTE)

- **Cell 68-72:** Uses the Synthetic Minority Oversampling Technique (SMOTE) to oversample the minority class in the training data to address the class imbalance. It then prints the shape and value counts of the resampled training target variable.

### 7. Model Training

- **Cell 74:** Creates a dictionary of three different classification models: Decision Tree, Random Forest, and XGBoost.
- **Cell 75 & 76:** Performs 5-fold cross-validation for each model on the SMOTE-resampled training data to evaluate their performance and prints the average accuracy.
- **Cell 79-80:** Based on the cross-validation results, Random Forest is chosen. It is then trained on the full SMOTE-resampled training data.

### 8. Model Evaluation

- **Cell 83:** Evaluates the trained Random Forest model on the test data and prints the accuracy score, confusion matrix, and classification report.
- **Cell 84:** Saves the trained model and the feature names to a file named `customer_churn_model.pkl`.

### 9. Predictive System

- **Cell 86-89:** Loads the saved model and encoders. It then creates a sample input data, preprocesses it using the saved encoders, and makes a prediction using the loaded model. The prediction and prediction probability are then printed.

### 10. Further Improvements

- **Cell 91:** Lists potential future improvements for the model, such as hyperparameter tuning, trying other models, and using different sampling techniques.
- **Cell 92:** As an example of trying another model, it trains a Logistic Regression model and evaluates its score on the test set.

## How to Run the Project

1.  Make sure you have Python and Jupyter Notebook installed.
2.  Install the required libraries by running:
    ```bash
    pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost
    ```
3.  Open the `Customer_Churn_Prediction_using_ML.ipynb` file in Jupyter Notebook.
4.  Run the cells in the notebook sequentially.

