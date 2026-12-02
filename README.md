<div align="center">

# Smart Crop Advisor

**Crop recommendation, fertilizer advice and plant disease detection using machine learning**

![Python](https://img.shields.io/badge/Python-3.6-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-1.1-000000?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.7-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0.23-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-GPL%20v3-blue)

Final year project by **[Satyajit Sahoo](https://github.com/satyajitdipu)**

<img src="screenshots/home.jpg" alt="Home page" width="800">

</div>

## Contents

- [About](#about)
- [Features](#features)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Model results](#model-results)
- [My improvements](#my-improvements)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Using the app](#using-the-app)
- [Project structure](#project-structure)
- [Datasets and notebooks](#datasets-and-notebooks)
- [Future work](#future-work)
- [License](#license)

## About

Farming supports a large part of India's population, and choosing the wrong crop, misjudging soil nutrients or missing a disease early can reduce a farmer's yield. This project brings three tools together in one website to support those decisions.

> [!WARNING]
> This is a proof of concept. The data has not been independently verified, so do not use the results for real farming decisions.

## Features

| Feature | You provide | You get |
| --- | --- | --- |
| **Crop recommendation** | N, P, K, pH, rainfall and city | The crop best suited to those conditions |
| **Fertilizer advice** | N, P, K and the crop | The largest nutrient imbalance and how to correct it |
| **Disease detection** | A leaf photo | The likely disease, its cause and treatment |

## Screenshots

| Crop recommendation | Fertilizer advice |
| :---: | :---: |
| ![Crop recommendation form](screenshots/crop-recommendation.jpg) | ![Fertilizer advice form](screenshots/fertilizer.jpg) |
| **Disease detection** | **Disease result** |
| ![Leaf photo upload form](screenshots/disease-detection.jpg) | ![Detected disease with cause and treatment](screenshots/disease-result.jpg) |

## How it works

```mermaid
flowchart LR
    A[Soil values and city] --> B[Weather API]
    B --> C[Random Forest]
    C --> D[Recommended crop]
    E[Soil values and crop] --> F[Compare with reference values]
    F --> G[Fertilizer advice]
    H[Leaf photo] --> I[ResNet9]
    I --> J[Disease and treatment]
```

## Model results

Crop recommendation accuracy on the test split, as recorded in [`Crop_Recommendation_Model.ipynb`](notebooks/Crop_Recommendation_Model.ipynb):

| Model | Accuracy |
| --- | ---: |
| XGBoost | 99.5% |
| Random Forest | 99.1% |
| Naive Bayes | 99.1% |
| SVM | 98.2% |
| Logistic Regression | 95.9% |
| Decision Tree | 91.1% |

## My improvements

Changes made in this project on top of the original open-source work:

**Analysis**

- Added six derived parameters: total NPK, N:P ratio, N:K ratio, temperature-humidity index, vapour pressure deficit and pH deviation
- Compared the original and extended parameters with repeated stratified cross-validation
- Tuned the Random Forest with a randomized search over six hyperparameters
- Added balanced accuracy, macro precision, recall and F1, Cohen's kappa, MCC, log loss, a confusion matrix and permutation importance
- Retrained the crop recommendation models

| Model | Original parameters (7) | Extended parameters (13) |
| --- | ---: | ---: |
| Random Forest | 99.50% | 99.50% |
| Naive Bayes | 99.50% | 99.11% |
| SVM | 98.14% | 97.68% |
| Logistic Regression | 96.80% | 97.30% |

*Mean accuracy over 5-fold cross-validation repeated 3 times, so these differ from the single-split results above. The derived parameters helped Logistic Regression and did not change Random Forest, so the website keeps the original seven.*

**Website**

- Redesigned every page with a responsive layout that works on phones
- Added drag-and-drop leaf upload with an image preview
- Reduced image sizes and removed Bootstrap and jQuery from the pages

**Fixes**

- Corrected a disease label that stopped Tomato Target Spot results from showing
- Prevented the fertilizer form from being submitted without a crop
- Added a missing `redirect` import

## Tech stack

| Area | Tools |
| --- | --- |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Backend | Python, Flask |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | PyTorch, torchvision |
| Data | NumPy, pandas, Matplotlib, seaborn |
| Weather | OpenWeatherMap API |

## Getting started

You need [Git](https://git-scm.com/download) and [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html).

1. Clone the repository:

   ```bash
   git clone https://github.com/satyajitdipu/Crop_Remodelling_and_Disease_Detection.git
   cd Crop_Remodelling_and_Disease_Detection
   ```

2. Create the environment and install the dependencies:

   ```bash
   conda create -n crop-advisor python=3.6.12
   conda activate crop-advisor
   pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
   ```

3. Start the app:

   ```bash
   cd app
   python app.py
   ```

4. Open the local URL printed in the terminal.

## Using the app

- **Crop recommendation:** N, P and K should be entered as a [ratio](https://www.gardeningknowhow.com/garden-how-to/soil-fertilizers/fertilizer-numbers-npk.htm). Choose a well-known city, because small towns may be missing from the [weather service](https://openweathermap.org/).
- **Fertilizer advice:** enter your soil nutrients and select the crop you want to grow.
- **Disease detection:** upload a clear photo of a single leaf.

<details>
<summary><b>Plants supported by disease detection</b></summary>

Apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry and tomato.

</details>

## Project structure

```text
├── app/               Flask website and the models it uses
│   ├── app.py         Routes and prediction code
│   ├── models/        Trained models loaded by the app
│   ├── static/        CSS, scripts and images
│   ├── templates/     HTML pages
│   └── utils/         ResNet9 model and advice text
├── Data-raw/          Original datasets
├── Data-processed/    Cleaned datasets used for training
├── models/            Models saved by the notebooks
├── notebooks/         Data preparation and training
└── screenshots/       Images used in this README
```

## Datasets and notebooks

| Topic | Dataset | Original author's notebook |
| --- | --- | --- |
| Crop recommendation | [Kaggle](https://www.kaggle.com/atharvaingle/crop-recommendation-dataset) | [Kaggle](https://www.kaggle.com/atharvaingle/what-crop-to-grow) |
| Fertilizer advice | [fertilizer.csv](Data-processed/fertilizer.csv) | Not applicable |
| Disease detection | [Kaggle](https://www.kaggle.com/vipoooool/new-plant-diseases-dataset) | [Kaggle](https://www.kaggle.com/atharvaingle/plant-disease-classification-resnet-99-2) |

This project's own copies of the notebooks are in [`notebooks/`](notebooks).

## Future work

- Collect more crop data to improve the recommendations
- Add more plant images to make disease detection more robust
- Move notebook code into reusable modules

## License

Licensed under the [GNU GPL v3](LICENSE). If you use this project, please credit both this repository and the original work by [Gladiator07](https://github.com/Gladiator07).
