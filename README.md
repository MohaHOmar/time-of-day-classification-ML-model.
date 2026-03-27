# 🧠 Time-of-Day Prediction — Machine Learning Project

A machine learning project that predicts the **time of day** (morning, afternoon, evening/night) using both **image data and text descriptions** from travel destinations.

---

## 🚀 Overview
This project explores multiple machine learning approaches to classify the time of day from:
- 🖼️ Images  
- 📝 Text descriptions  

We compare **traditional ML**, **deep learning**, and **transformer-based models** to understand their strengths and trade-offs.

---

## 🎯 Task
- **Type:** Multi-class classification  
- **Classes:** Morning, Afternoon, Evening/Night  
- **Inputs:**
  - Images (CNN, KNN)
  - Text descriptions (Transformer)

---

## 📊 Dataset
- Travel destination dataset  
- Contains:
  - Images  
  - Text descriptions  
- Includes preprocessing such as:
  - Image resizing & normalization  
  - Text cleaning (lowercase, punctuation removal, etc.)  

---

## 🤖 Models

### 🔹 K-Nearest Neighbors (Baseline)
- Handcrafted image features (color & brightness)
- Simple and fast  
- ❌ Weak performance  

---

### 🔹 Transformer (RoBERTa)
- Uses text descriptions  
- Captures semantic meaning  
- ⚖️ Good performance (~76%)  

---

### 🔹 CNN (EfficientNetV2-L)
- Transfer learning with pretrained model  
- Custom classification head  
- ✅ Best performance (~87%)  

---

## 📈 Results

| Model        | Input Type | Accuracy |
|-------------|-----------|---------|
| KNN         | Images    | 53.3%   |
| RoBERTa     | Text      | 76.4%   |
| CNN         | Images    | **87.4%** |

👉 **Best Model:** CNN (EfficientNetV2-L)

---

## 🔍 Key Insights
- CNN performs best due to strong feature extraction  
- Transformer works well for text understanding  
- KNN struggles with complex image patterns  
- Class imbalance affects performance  

---

## ⚙️ Tech Stack
- Python  
- Scikit-learn  
- TensorFlow / Keras  
- Hugging Face Transformers  
- Pandas / NumPy  


🔮 Future Work
Improve dataset size & quality
Apply class balancing techniques
Combine image + text (multimodal model)
Better hyperparameter tuning
👨‍💻 Authors
Mohammad Omar
Adnan Odeh
Alaa Faraj
