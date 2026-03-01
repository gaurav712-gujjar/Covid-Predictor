from flask import Flask, request, render_template
import joblib
import pymysql

app = Flask(__name__)

# Load your trained model
model = joblib.load("lr_covid_toy.pkl")

# Connect to MySQL
conn = pymysql.connect(
    host='localhost',
    user='root',
    password='1234',  # make sure this is a string
    database='machine_learning'
)
cursor = conn.cursor()

# Mapping dictionaries for categorical inputs
gender_map = {"Male": 1, "Female": 0}
cough_map  = {"Mild": 0, "Strong": 1}
city_map   = {"Bangalore": 0, "Delhi": 1, "Kolkata": 2, "Mumbai": 3}

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect input from form and convert to correct types
        age    = float(request.form["age"])
        gender = gender_map[request.form["gender"]]
        fever  = float(request.form["fever"])
        cough  = cough_map[request.form["cough"]]
        city   = city_map[request.form["city"]]

        # Prepare input for the model as a list of lists
        input_data = [[age, gender, fever, cough, city]]

        # Predict using the model
        prediction = model.predict(input_data)
        numeric_result = int(prediction[0])  # convert NumPy type to Python int

        Result = "Yes" if numeric_result == 1 else "No"


        # Insert into MySQL database
        query = '''INSERT INTO prediction (age, gender, fever, cough, city, Result)
                   VALUES (%s, %s, %s, %s, %s, %s)'''
        values = (age, gender, fever, cough, city, Result)
        cursor.execute(query, values)
        conn.commit()

        # Render result page
        return render_template("result.html", result=Result)

    except Exception as e:
        return f"An error occurred: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)