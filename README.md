# 🍎 Fruit Detection with Benefits (Django + ML)

A web app that predicts the **fruit** from an uploaded image and shows its
**biological name** and **health benefits** (loaded from a CSV).

## Features
- Upload a fruit image
- ML model (7 fruit classes) predicts the fruit
- Displays fruit name, biological name, benefits
- Django UI, SQLite storage

## Tech Stack
Python 3 · Django 5 · OpenCV · scikit-learn/CNN · Pandas · NumPy · SQLite

## Setup
git clone https://github.com/sujal1702/fruit_ml.git
cd fruit_ml
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
# open http://127.0.0.1:8000/

## Usage
Upload a fruit photo → see predicted name + bio name + benefits.

## Author
**Sujal Pujari**
