@"
# 🍎 Fruit Detection with Benefits

This is a **Django + Machine Learning project** that predicts the type of fruit from an uploaded image.  
Along with the fruit name, it also shows its **biological name** and **health benefits** (from a CSV dataset).  

---

## 🚀 Features
- Upload a fruit image.  
- AI model (trained on 7 fruit classes) predicts the fruit.  
- Displays:
  - Fruit Name  
  - Biological Name  
  - Benefits  
- Uses SQLite for storage and CSV dataset for fruit info.  

---

## 🛠️ Tech Stack
- Python 3.x  
- Django 5.x  
- OpenCV  
- scikit-learn / CNN model  
- Pandas / NumPy  
- SQLite3  

---

## 📂 Project Structure
fruit_ml/
│── fruit_detection/ # Django project
│── dataset/ # Images + fruit_info.csv
│── ml_model/ # Trained ML models
│── templates/ # HTML templates
│── manage.py
│── README.md


---

## ⚡ Setup Instructions
```bash
git clone https://github.com/sujal1702/fruit_ml.git
cd fruit_ml
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
