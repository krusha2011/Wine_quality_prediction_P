from flask import Flask,request,jsonify
import pickle

app=Flask(__name__)

model=pickle.load(open('model.pkl','rb'))

@app.route('/')
def home():
    return "API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    # Make sure all 11 features are provided
    features = [
        data["fixed acidity"],
        data["volatile acidity"],
        data["citric acid"],
        data["residual sugar"],
        data["chlorides"],
        data["free sulfur dioxide"],
        data["total sulfur dioxide"],
        data["density"],
        data["pH"],
        data["sulphates"],
        data["alcohol"]
    ]
    
    # Predict
    result = model.predict([features])
    
    return jsonify({"quality": float(result[0])})

if __name__=="__main__":
    app.run(debug=True)