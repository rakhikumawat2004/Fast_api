# Insurance Charges Prediction API 🏥

A Machine Learning API built with **FastAPI** that predicts medical insurance charges using Linear Regression.

---

## 📁 Project Structure

```
deltro/
├── app.py                    # FastAPI application
├── model_training.py         # ML model training script
├── lr_model.pkl              # Saved trained model
├── insurance - insurance.csv # Dataset
├── requirements.txt          # Dependencies
└── README.md                 # Project documentation
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| FastAPI | API Framework |
| Uvicorn | ASGI Server |
| Scikit-learn | Machine Learning |
| Pandas | Data Processing |
| Joblib | Model Saving/Loading |
| Pydantic | Data Validation |

---

## ⚙️ Installation

### 1. Clone the project
```bash
cd insurance_api/deltro
```

### 2. Activate virtual environment
```bash
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🤖 Model Training

```bash
python model_training.py
```

This will:
- Load the insurance dataset
- Encode categorical columns (sex, smoker, region)
- Train a Linear Regression model
- Save the model as `lr_model.pkl`

---

## 🚀 Run the API

```bash
uvicorn app:app --reload
```

Server will start at:
```
http://127.0.0.1:8000
```

---

## 📖 API Documentation

| URL | Description |
|-----|-------------|
| `http://127.0.0.1:8000/docs` | Swagger UI (Interactive Testing) |
| `http://127.0.0.1:8000/redoc` | ReDoc UI (Clean Documentation) |

---

## 📌 API Endpoints

### GET `/`
Health check endpoint.

**Response:**
```json
{
  "message": "Insurance Charges Prediction API is running!"
}
```

---

### POST `/predict`
Predict insurance charges based on user input.

**Request Body:**
```json
{
  "age": 30,
  "sex": 1,
  "bmi": 25.5,
  "children": 1,
  "smoker": 0,
  "region": 2
}
```

**Response:**
```json
{
  "predicted_charges": 4191.24
}
```

---

## 🔢 Input Field Reference

| Field | Type | Values |
|-------|------|--------|
| `age` | int | 18 - 64 |
| `sex` | int | 0 = female, 1 = male |
| `bmi` | float | e.g. 25.5 |
| `children` | int | 0 - 5 |
| `smoker` | int | 0 = no, 1 = yes |
| `region` | int | 0 = northeast, 1 = northwest, 2 = southeast, 3 = southwest |

---

## 📊 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression |
| Dataset | insurance.csv |
| Target | Medical Charges (USD) |
| Encoding | Label Encoding |
| Train/Test Split | 80% / 20% |

---

## 💡 Example Tests

**Non-Smoker (Low Charges):**
```json
{
  "age": 25,
  "sex": 0,
  "bmi": 22.0,
  "children": 0,
  "smoker": 0,
  "region": 1
}
```

**Smoker (High Charges):**
```json
{
  "age": 45,
  "sex": 1,
  "bmi": 30.0,
  "children": 2,
  "smoker": 1,
  "region": 2
}
```
