# ML Project - Iris Classification

## 📋 Project Overview
This is a complete machine learning project demonstrating the classification of Iris flowers using multiple ML algorithms. The project showcases proper Git workflow practices for ML projects, including structured code organization, incremental commits, and version control.

## 🎯 Objective
Build and compare multiple classification models (Random Forest, Logistic Regression, SVM) to predict Iris flower species based on sepal and petal measurements.

## 📁 Project Structure
```
Github_MLops/
│
├── code/                           # Python source code
│   ├── data_preprocessing.py      # Data loading and preprocessing
│   ├── train_model.py             # Model training functions
│   └── evaluate_model.py          # Model evaluation and metrics
│
├── data/                          # Dataset folder
│   ├── iris_dataset.csv          # Iris flower dataset
│   └── README.md                 # Data description
│
├── notebooks/                     # Jupyter notebooks
│   └── iris_classification.ipynb # Complete ML pipeline notebook
│
├── models/                        # Saved models (created during training)
│
├── .gitignore                     # Git ignore file
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Agrawalchirag999/Github_MLops.git
cd Github_MLops
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Running Python Scripts

1. **Preprocess Data:**
```bash
cd code
python data_preprocessing.py
```

2. **Train Models:**
```bash
python train_model.py
```

3. **Evaluate Models:**
```bash
python evaluate_model.py
```

### Running Jupyter Notebook

1. Launch Jupyter:
```bash
jupyter notebook
```

2. Open `notebooks/iris_classification.ipynb` and run all cells

## 📊 Dataset

The Iris dataset contains 150 samples of iris flowers with the following features:
- **sepal_length**: Length of the sepal (cm)
- **sepal_width**: Width of the sepal (cm)
- **petal_length**: Length of the petal (cm)
- **petal_width**: Width of the petal (cm)
- **species**: Target variable (setosa, versicolor, virginica)

## 🤖 Models

The project implements three classification algorithms:

1. **Random Forest Classifier**
   - Ensemble learning method
   - Robust to overfitting
   - Feature importance analysis

2. **Logistic Regression**
   - Simple and interpretable
   - Fast training
   - Good baseline model

3. **Support Vector Machine (SVM)**
   - Effective in high-dimensional spaces
   - RBF kernel for non-linear classification
   - Memory efficient

## 📈 Results

Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

## 🔄 Git Workflow

This project demonstrates proper Git workflow for ML projects:
- ✅ Structured folder organization
- ✅ Incremental commits with meaningful messages
- ✅ Separation of code, data, and notebooks
- ✅ Proper .gitignore for Python projects
- ✅ Version control for reproducibility

## 📝 Lab Assignment

**Lab 1: Git Workflow for ML Projects**

**Goal:** Learn version control for ML code and datasets.

**Tasks:**
- ✅ Create a new Git repository for a simple ML project
- ✅ Add code, data, and notebook folders
- ✅ Commit incremental changes
- ✅ Push to GitHub

**Expected Outcome:** Repository showing structured commits and version history.

## 👤 Author
Chirag Agrawal

## 📄 License
This project is for educational purposes as part of MLOps coursework.

## 🙏 Acknowledgments
- Iris Dataset: UCI Machine Learning Repository
- Course: MLOps (Semester 7)
