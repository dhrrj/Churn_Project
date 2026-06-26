# Customer Churn Prediction

## Brief One-Line Summary
A machine learning project that predicts whether a customer is likely to churn and helps businesses take proactive retention actions.

## Overview
This project builds a customer churn prediction system using historical telecom customer data. It trains multiple classification models, evaluates their performance, and provides a Streamlit-based web app for making real-time churn predictions based on customer attributes.

## Problem Statement
Customer churn is a major challenge for subscription-based businesses because losing customers directly affects revenue and growth. The goal of this project is to identify customers at risk of leaving and enable timely intervention through targeted retention strategies.

## Dataset
The project uses a customer churn dataset stored in:
- Data/Customer_Churn.csv

The dataset contains customer-related features such as tenure, monthly charges, total charges, contract type, internet service, payment method, and other billing or service usage attributes.

## Tools and Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Jupyter Notebook

## Methods
The project follows a typical machine learning workflow:
1. Data loading and preprocessing
2. Exploratory data analysis
3. Feature engineering and encoding
4. Training multiple classification models
5. Evaluating model performance
6. Saving the best-performing models
7. Deploying the model through a Streamlit web app

## Key Insights
- Customers with shorter tenure are more likely to churn.
- Higher monthly and total charges may indicate a higher churn risk.
- Contract type, internet service, and payment method are important predictors of customer churn.
- Early identification of churn-prone customers can improve retention strategies.

## Dashboard / Model / Output
The project includes:
- A trained churn prediction model saved in the Models folder
- A Streamlit app for interactive prediction
- A simple interface where users can enter customer details and receive churn probability and risk level

## How to Run This Project
1. Clone the repository
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. If the model files are missing, train the models in the notebook and save them in the Models folder.

## Results and Conclusion
The project demonstrates how machine learning can be used to predict customer churn with reasonable accuracy. By identifying customers likely to leave, businesses can focus retention efforts more effectively and reduce customer loss.

## Future Work
Possible improvements include:
- Adding more advanced feature engineering
- Comparing additional models such as LightGBM and CatBoost
- Performing hyperparameter tuning for better performance
- Integrating the model into a real business dashboard or CRM system
- Deploying the app on cloud platforms such as Streamlit Cloud or Heroku
