# Crop Recommendation and Plant Disease Detection 🌿
#### Final year project: an ML and DL based website which recommends the best crop to grow, suggests fertilizers and detects plant diseases from leaf images.

## AUTHOR
**Satyajit Sahoo** ([@satyajitdipu](https://github.com/satyajitdipu))



## DISCLAIMER ⚠️
This is a POC(Proof of concept) kind-of project. The data used here comes up with no guarantee from the creator. So, don't use it for making farming decisions. If you do so, the creator is not responsible for anything. However, this project presents the idea that how we can use ML/DL into precision farming if developed at large scale and with authentic and verified data.

## SCREENSHOTS 📸
### Home
![Home page](screenshots/home.jpg)

| Crop recommendation | Fertilizer suggestion |
| --- | --- |
| ![Crop recommendation form](screenshots/crop-recommendation.jpg) | ![Fertilizer suggestion form](screenshots/fertilizer.jpg) |

| Disease detection | Disease result |
| --- | --- |
| ![Leaf photo upload form](screenshots/disease-detection.jpg) | ![Detected disease with cause and treatment](screenshots/disease-result.jpg) |

## MOTIVATION 💪
- Farming is one of the major sectors that influences a country’s economic growth. 

- In country like India, majority of the population is dependent on agriculture for their livelihood. Many new technologies, such as Machine Learning and Deep Learning, are being implemented into agriculture so that it is easier for farmers to grow and maximize their yield. 

- This project presents a website in which the following applications are implemented; Crop recommendation, Fertilizer recommendation and Plant disease prediction, respectively. 

    - In the crop recommendation application, the user can provide the soil data from their side and the application will predict which crop should the user grow. 
    
    - For the fertilizer recommendation application, the user can input the soil data and the type of crop they are growing, and the application will predict what the soil lacks or has excess of and will recommend improvements. 
    
    - For the last application, that is the plant disease prediction application, the user can input an image of a diseased plant leaf, and the application will predict what disease it is and will also give a little background about the disease and suggestions to cure it.

## DATA SOURCE 📊
- [Crop recommendation dataset ](https://www.kaggle.com/atharvaingle/crop-recommendation-dataset) (custom built dataset)
- [Fertilizer suggestion dataset](Data-processed/fertilizer.csv) (custom built dataset)
- [Disease detection dataset](https://www.kaggle.com/vipoooool/new-plant-diseases-dataset)

## Notebooks 📓
The data preparation and model training notebooks are in [`notebooks/`](notebooks). The original author's versions are on Kaggle:
- [Crop Recommendation](https://www.kaggle.com/atharvaingle/what-crop-to-grow)
- [Disease Detection](https://www.kaggle.com/atharvaingle/plant-disease-classification-resnet-99-2)

# Built with 🛠️
<code><img height="30" src="https://raw.githubusercontent.com/github/explore/80688e429a7d4ef2fca1e82350fe8e3517d3494d/topics/python/python.png"></code>
<code><img height="30" src="https://raw.githubusercontent.com/github/explore/80688e429a7d4ef2fca1e82350fe8e3517d3494d/topics/html/html.png"></code>
<code><img height="30" src="https://raw.githubusercontent.com/github/explore/80688e429a7d4ef2fca1e82350fe8e3517d3494d/topics/css/css.png"></code>
<code><img height="30" src="https://raw.githubusercontent.com/github/explore/80688e429a7d4ef2fca1e82350fe8e3517d3494d/topics/javascript/javascript.png"></code>
<code><img height="30" src="https://github.com/tomchen/stack-icons/raw/master/logos/bootstrap.svg"></code>
<code><img height="30" src="https://raw.githubusercontent.com/github/explore/80688e429a7d4ef2fca1e82350fe8e3517d3494d/topics/git/git.png"></code>
<code><img height="30" src="https://symbols.getvecta.com/stencil_80/56_flask.3a79b5a056.jpg"></code>
<code><img height="30" src="https://cdn.iconscout.com/icon/free/png-256/heroku-225989.png"></code>

<code><img height="30" src="https://raw.githubusercontent.com/numpy/numpy/7e7f4adab814b223f7f917369a72757cd28b10cb/branding/icons/numpylogo.svg"></code>
<code><img height="30" src="https://raw.githubusercontent.com/pandas-dev/pandas/761bceb77d44aa63b71dda43ca46e8fd4b9d7422/web/pandas/static/img/pandas.svg"></code>
<code><img height="30" src="https://matplotlib.org/_static/logo2.svg"></code>
<code><img height="30" src="https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Scikit_learn_logo_small.svg/1280px-Scikit_learn_logo_small.svg.png"></code>
<code><img height="30" src="https://raw.githubusercontent.com/pytorch/pytorch/39fa0b5d0a3b966a50dcd90b26e6c36942705d6d/docs/source/_static/img/pytorch-logo-dark.svg"></code>


## How to use 💻
- Crop Recommendation system ==> enter the corresponding nutrient values of your soil, state and city. Note that, the N-P-K (Nitrogen-Phosphorous-Pottasium) values to be entered should be the ratio between them. Refer [this website](https://www.gardeningknowhow.com/garden-how-to/soil-fertilizers/fertilizer-numbers-npk.htm) for more information.
Note: When you enter the city name, make sure to enter mostly common city names. Remote cities/towns may not be available in the [Weather API](https://openweathermap.org/) from where humidity, temperature data is fetched.

- Fertilizer suggestion system ==> Enter the nutrient contents of your soil and the crop you want to grow. The algorithm will tell which nutrient the soil has excess of or lacks. Accordingly, it will give suggestions for buying fertilizers.

- Disease Detection System ==> Upload an image of leaf of your plant. The algorithm will tell the crop type and whether it is diseased or healthy. If it is diseased, it will tell you the cause of the disease and suggest you how to prevent/cure the disease accordingly.
Note that, for now it only supports following crops

<details>
  <summary>Supported crops
</summary>

- Apple
- Blueberry
- Cherry
- Corn
- Grape
- Pepper
- Orange
- Peach
- Potato
- Soybean
- Strawberry
- Tomato
- Squash
- Raspberry
</details>

## How to run locally 🛠️
Make sure you have [git](https://git-scm.com/download) and [Anaconda](https://www.anaconda.com/) or [miniconda](https://docs.conda.io/en/latest/miniconda.html) installed, then run:
```
git clone https://github.com/satyajitdipu/Crop_Remodelling_and_Disease_Detection.git
cd Crop_Remodelling_and_Disease_Detection
conda create -n crop-advisor python=3.6.12
conda activate crop-advisor
pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
cd app
python app.py
```
Open the localhost URL printed in the terminal.



## Further Improvements 📈
- Clean up the CSS (currently split between files and inline styles)
- Improve the frontend
- Collect more crop data to make the recommendations more accurate
- Collect more plant images to make disease detection more robust
- Move notebook code into reusable modules

## REFERENCES 📚
**Base project**
- [Gladiator07/Harvestify](https://github.com/Gladiator07/Harvestify): the original open-source project (GPL v3) that this project builds on

**Papers**
- He et al., *Deep Residual Learning for Image Recognition*, 2015. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) (residual networks, the basis of ResNet9)
- Hughes and Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, 2015. [arXiv:1511.08060](https://arxiv.org/abs/1511.08060) (PlantVillage)
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, 2016. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) (leaf heatmap)
- Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions*, 2017. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) (SHAP, crop explanations)
- Breiman, *Random Forests*, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324) (crop model)
- *Explainable vision transformer enabled convolutional neural network for plant disease identification: PlantXViT*, 2022. [arXiv:2207.07919](https://arxiv.org/abs/2207.07919)
- *A deep learning based approach for automated plant disease classification using vision transformer*, 2022. [PMC9262884](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9262884/)
- *Artificial Intelligence-Based Drone System for Multiclass Plant Disease Detection Using an Improved Efficient Convolutional Neural Network*, 2022. [PMC9218756](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9218756/)

**Tools and services**
- [Flask](https://flask.palletsprojects.com/), [scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/), [SHAP](https://shap.readthedocs.io/)
- [OpenWeatherMap API](https://openweathermap.org/api) (temperature and humidity)

Datasets are listed under [Data source](#data-source-).
