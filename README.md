# GameScope - Video Game Sales Prediction

GameScope is an end-to-end Machine Learning web application built with Python and Flask. It uses a tuned Random Forest Regressor to predict the global sales (in millions of copies) of video games based on historical data, budget, marketing spend, and more.

## Prerequisites
Make sure you have Python installed and the required dependencies. If you don't have them installed yet, you can install them using:
```bash
pip install pandas numpy scikit-learn flask
```

## How to Run the Project

Running the project is a simple two-step process:

### Step 1: Train the Machine Learning Model
Before starting the web application, you must train the AI model. The training script loads the dataset, cleans the data, tunes the `RandomForestRegressor`, and saves the final model as `model.pkl`.

1. Open your terminal in the project folder: `c:\Users\thanv\OneDrive\Desktop\Video_game_sales`
2. Run the training script:
```bash
python train.py
```
*Wait for the script to finish. It will print out the Mean Absolute Error and the Overall Accuracy (R² Score).*

### Step 2: Start the Web Application
Once the `model.pkl` file has been generated, you can start the Flask web server.

1. In the same terminal, run:
```bash
python app.py
```
2. The terminal will display `* Running on http://127.0.0.1:5000`.
3. Open your web browser and navigate to: **http://127.0.0.1:5000**

## How to Use the Dashboard
1. Fill in all the game details (Budget, Marketing, Platform, Scores, etc.) on the left side of the home page.
2. Click the **Predict Global Sales** button.
3. You will be redirected to a dedicated Prediction Dashboard displaying the predicted sales number, the model's confidence interval, and a financial chart comparing your input budget to the predicted outcome.
