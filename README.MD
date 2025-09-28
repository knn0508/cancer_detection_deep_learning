# Breast Cancer Detection using Neural Networks

This project implements a binary classification model to predict whether a breast cancer tumor is malignant (M) or benign (B) using machine learning techniques with Keras/TensorFlow.

## Dataset

The project uses the [breast_cancer.csv](breast_cancer.csv) dataset which contains 569 samples with 30 features computed from digitized images of breast mass. The features describe characteristics of cell nuclei present in the images.

### Features
The dataset includes measurements for:
- **Mean values** (10 features): radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
- **Standard error values** (10 features): SE measurements for all the above features  
- **Worst/largest values** (10 features): Largest values for all the above features

### Target Variable
- `diagnosis`: M = malignant, B = benign (converted to 1 and 0 respectively)

## Project Structure
├── Breast cancer.ipynb # Main Jupyter notebook with complete analysis ├── breast_cancer.csv # Dataset file └── README.md # Project documentation


## Implementation Overview

### 1. Data Preprocessing
- **Data Loading**: Load dataset using pandas
- **Data Cleaning**: Remove unnecessary columns (`id`, `Unnamed: 32`)
- **Label Encoding**: Convert diagnosis labels (M→1, B→0)
- **Feature Scaling**: Apply MinMaxScaler for normalization
- **Train-Test Split**: 75% training, 25% testing (random_state=42)

### 2. Exploratory Data Analysis
- Dataset shape: 569 samples × 33 columns (after preprocessing: 31 columns)
- Class distribution visualization using bar plots and count plots
- Statistical summary of all features
- No missing values in the dataset

### 3. Neural Network Architecture

The model uses a Sequential neural network with the following architecture:

```python
model = Sequential()
model.add(Dense(16, input_dim=30, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(1, activation='sigmoid'))

## **Model Performance**

The neural network demonstrates strong performance on this binary classification task:

- **High Accuracy**: Achieves >97% accuracy on validation set
- **Good Generalization**: Consistent performance between training and validation
- **Efficient Architecture**: Simple yet effective network with minimal parameters

## **Future Improvements**

- Implement cross-validation for more robust evaluation
- Experiment with different architectures (more layers, different activation functions)
- Feature importance analysis to identify most predictive features
- Hyperparameter tuning (learning rate, batch size, network architecture)
- Add early stopping to prevent overfitting
License
This project is for educational purposes. The dataset is publicly available and commonly used for machine learning tutorials and research.