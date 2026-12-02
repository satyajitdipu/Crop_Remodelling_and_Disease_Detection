# Importing essential libraries and modules

from flask import Flask, render_template, request, redirect
from markupsafe import Markup
import numpy as np
import pandas as pd
from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
import requests
import config
import pickle
import io
import torch
from torchvision import transforms
from PIL import Image, ImageOps, UnidentifiedImageError
from utils.model import load_disease_model
from utils.explain import CropExplainer, grad_cam, overlay
# ==============================================================================================

# -------------------------LOADING THE TRAINED MODELS -----------------------------------------------

# Loading plant disease classification model

disease_classes = ['Apple___Apple_scab',
                   'Apple___Black_rot',
                   'Apple___Cedar_apple_rust',
                   'Apple___healthy',
                   'Blueberry___healthy',
                   'Cherry_(including_sour)___Powdery_mildew',
                   'Cherry_(including_sour)___healthy',
                   'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
                   'Corn_(maize)___Common_rust_',
                   'Corn_(maize)___Northern_Leaf_Blight',
                   'Corn_(maize)___healthy',
                   'Grape___Black_rot',
                   'Grape___Esca_(Black_Measles)',
                   'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
                   'Grape___healthy',
                   'Orange___Haunglongbing_(Citrus_greening)',
                   'Peach___Bacterial_spot',
                   'Peach___healthy',
                   'Pepper,_bell___Bacterial_spot',
                   'Pepper,_bell___healthy',
                   'Potato___Early_blight',
                   'Potato___Late_blight',
                   'Potato___healthy',
                   'Raspberry___healthy',
                   'Soybean___healthy',
                   'Squash___Powdery_mildew',
                   'Strawberry___Leaf_scorch',
                   'Strawberry___healthy',
                   'Tomato___Bacterial_spot',
                   'Tomato___Early_blight',
                   'Tomato___Late_blight',
                   'Tomato___Leaf_Mold',
                   'Tomato___Septoria_leaf_spot',
                   'Tomato___Spider_mites Two-spotted_spider_mite',
                   'Tomato___Target_Spot',
                   'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
                   'Tomato___Tomato_mosaic_virus',
                   'Tomato___healthy']

disease_model, disease_info = load_disease_model(disease_classes)


# Loading crop recommendation model

crop_recommendation_model_path = 'models/RandomForest.pkl'
crop_recommendation_model = pickle.load(
    open(crop_recommendation_model_path, 'rb'))
crop_explainer = CropExplainer(crop_recommendation_model)
CROP_INPUTS = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature (°C)', 'Humidity (%)', 'Soil pH', 'Rainfall (mm)']


# =========================================================================================

# Custom functions for calculations


def weather_fetch(city_name):
    """
    Fetch the current weather of a city
    :params: city_name
    :return: (temperature in Celsius, humidity), or None if unavailable
    """
    if not config.weather_api_key:
        app.logger.error('OPENWEATHER_API_KEY is not set')
        return None
    try:
        response = requests.get('https://api.openweathermap.org/data/2.5/weather',
                                params={'appid': config.weather_api_key, 'q': city_name}, timeout=10)
        if response.status_code != 200:
            app.logger.warning('Weather service returned %s', response.status_code)
            return None
        main = response.json()['main']
        return round(main['temp'] - 273.15, 2), main['humidity']
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        # Log the type only: the message can contain the URL and API key
        app.logger.warning('Weather lookup failed: %s', type(error).__name__)
        return None


def predict_image(img):
    """
    Predict the disease in a leaf image
    :params: image bytes
    :return: dict with the top 3 classes, a confidence flag and a Grad-CAM heatmap
    """
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(img))).convert('RGB')
    size = disease_info['size']
    steps = [transforms.Resize((size, size)), transforms.ToTensor()]
    if disease_info['mean']:
        steps.append(transforms.Normalize(disease_info['mean'], disease_info['std']))
    inputs = transforms.Compose(steps)(image).unsqueeze(0)

    probabilities, cam = grad_cam(disease_model, disease_info['pool'], inputs)
    best = probabilities.argsort()[::-1][:3]
    return {
        'label': disease_classes[best[0]],
        'top': [{'name': disease_classes[i].replace('___', ': ').replace('_', ' '),
                 'percent': float(probabilities[i]) * 100} for i in best],
        'uncertain': bool(probabilities[best[0]] < disease_info['threshold']),
        'heatmap': overlay(image, cam),
    }

# ===============================================================================================
# ------------------------------------ FLASK APP -------------------------------------------------


app = Flask(__name__)

# render home page


@ app.route('/')
def home():
    title = 'Smart Crop Advisor - Home'
    return render_template('index.html', title=title)

# render crop recommendation form page


@ app.route('/crop-recommend')
def crop_recommend():
    title = 'Smart Crop Advisor - Crop Recommendation'
    return render_template('crop.html', title=title)

# render fertilizer recommendation form page


@ app.route('/fertilizer')
def fertilizer_recommendation():
    title = 'Smart Crop Advisor - Fertilizer Suggestion'

    return render_template('fertilizer.html', title=title)

# render disease prediction input page




# ===============================================================================================

# RENDER PREDICTION PAGES

# render crop recommendation result page


@ app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    title = 'Smart Crop Advisor - Crop Recommendation'

    if request.method == 'POST':
        N = int(request.form['nitrogen'])
        P = int(request.form['phosphorous'])
        K = int(request.form['pottasium'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # state = request.form.get("stt")
        city = request.form.get("city")

        weather = weather_fetch(city)
        if weather is None:
            return render_template('try_again.html', title=title)

        temperature, humidity = weather
        data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        probabilities = crop_recommendation_model.predict_proba(data)[0]
        order = probabilities.argsort()[::-1][:3]
        top = [{'name': crop_recommendation_model.classes_[i], 'percent': probabilities[i] * 100}
               for i in order if probabilities[i] > 0]
        reasons = crop_explainer.reasons(data, top[0]['name'], CROP_INPUTS)
        return render_template('crop-result.html', prediction=top[0]['name'], top=top,
                               reasons=reasons, title=title)

# render fertilizer recommendation result page


@ app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'Smart Crop Advisor - Fertilizer Suggestion'

    crop_name = str(request.form['cropname'])
    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])
    # ph = float(request.form['ph'])

    df = pd.read_csv('Data/fertilizer.csv')

    nr = df[df['Crop'] == crop_name]['N'].iloc[0]
    pr = df[df['Crop'] == crop_name]['P'].iloc[0]
    kr = df[df['Crop'] == crop_name]['K'].iloc[0]

    n = nr - N
    p = pr - P
    k = kr - K
    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]
    if max_value == "N":
        if n < 0:
            key = 'NHigh'
        else:
            key = "Nlow"
    elif max_value == "P":
        if p < 0:
            key = 'PHigh'
        else:
            key = "Plow"
    else:
        if k < 0:
            key = 'KHigh'
        else:
            key = "Klow"

    response = Markup(str(fertilizer_dic[key]))

    return render_template('fertilizer-result.html', recommendation=response, title=title)

# render disease prediction result page


@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'Smart Crop Advisor - Disease Detection'

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files.get('file')
        if not file:
            return render_template('disease.html', title=title)
        try:
            result = predict_image(file.read())
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            error = 'That file could not be read as an image. Choose a JPG or PNG photo.'
            return render_template('disease.html', title=title, error=error), 400
        advice = Markup(str(disease_dic[result['label']]))
        return render_template('disease-result.html', prediction=advice, result=result, title=title)
    return render_template('disease.html', title=title)


# ===============================================================================================
if __name__ == '__main__':
    app.run(debug=False)
