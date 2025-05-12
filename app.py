from flask import Flask, request, render_template
import joblib
import numpy as np

# Initialize the Flask app
app = Flask(__name__)

# Load the entire pipeline (includes scaler and model)
pipeline = joblib.load('C:\\Users\\tejus\\OneDrive\\Desktop\\Projects\\House Price Prediction\\pipeline.pkl')

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Predict route
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get data from the form
        square_footage = float(request.form['square_footage'])
        num_bedrooms = int(request.form['num_bedrooms'])
        num_bathrooms = int(request.form['num_bathrooms'])
        year_built = int(request.form['year_built'])
        lot_size = float(request.form['lot_size'])
        garage_size = int(request.form['garage_size'])
        neighborhood_quality = int(request.form['neighborhood_quality'])
        
        # Create the input feature array
        features = np.array([[square_footage, num_bedrooms, num_bathrooms, year_built, lot_size, garage_size, neighborhood_quality]])
        
        # Make the prediction using the entire pipeline (which handles scaling and prediction)
        predicted_price = pipeline.predict(features)[0]
        
        return render_template('index.html', prediction_text=f'Predicted House Price: ${predicted_price:,.2f}')

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
