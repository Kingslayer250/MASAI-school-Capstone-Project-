# Flipkart Order Intelligence & Support System

This repository contains the **Flipkart Order Intelligence & Support System**, a comprehensive AI-powered platform designed to enhance customer support operations. The system leverages Machine Learning (ML) for predicting order return risks, Deep Learning (DL) for classifying product images using Transfer Learning, and a conversational agent built with LangGraph to handle user queries dynamically.

---

## 🚀 Project Overview

The project is structured into three main phases, followed by an interactive Streamlit web dashboard:

1. **Part 1: Return Risk Prediction (Core ML Pipeline)**
   - Preprocesses customer order and transaction data.
   - Builds a Random Forest Classifier optimized via Grid Search and Stratified Cross-Validation.
   - Addresses class imbalance and optimizes decision thresholds using Precision-Recall trade-offs.

2. **Part 2: Product Image Classification (Transfer Learning)**
   - Leverages a pre-trained ResNet-18 architecture on the Fashion-MNIST dataset.
   - Performs initial training with frozen weights (backbone) followed by fine-tuning of deeper convolutional layers.
   - Identifies frequently confused product categories through confusion matrix error analysis.

3. **Part 3: LangGraph Intelligent Support Agent**
   - Implements a conversational customer support chatbot using a semantic + pattern hybrid intent classifier.
   - Features dynamic retrieval augmented generation (RAG) over knowledge bases and policy documents using FAISS.
   - Tracks entity memory, tracks context over multi-turn dialogues, and resolves pronouns.

4. **Web Interface (`app.py`)**
   - Streamlit web application providing a chat interface, risk dashboard, visual product classifier, and system status indicator.

---

## 📁 Repository Structure

```
.
├── artifacts/                  # Trained model binaries and serialized files
├── data/                       # Datasets and local databases
├── knowledge_base/             # JSON-based structured support articles
├── plots/                      # Evaluation curves and confusion matrices
├── app.py                      # Streamlit interactive application
├── evaluation_metrics.txt      # Automated agent test results
├── part1_return_risk_prediction.py # ML return risk model pipeline
├── part2_image_classification.py # PyTorch ResNet-18 classifier
├── part3.py                    # LangGraph conversational agent logic
├── policy_document.txt         # Flipkart customer support policy guide
├── requirements.txt            # Project dependencies
├── run_all.py                  # Master runner script
└── test_chatbot.py             # Chatbot evaluation test runner
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. **Install dependencies:**
   Make sure you have Python 3.9+ installed. Run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline (train models and generate plots):**
   ```bash
   python run_all.py
   ```
   *Options:*
   - `python run_all.py --part1` (Only train the Return Risk Prediction model)
   - `python run_all.py --part2` (Only run Product Image Classification)
   - `python run_all.py --part3` (Only run the LangGraph Agent check)

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 📊 Evaluation & Results

The conversational support chatbot is regularly evaluated using `test_chatbot.py` over simulated user queries:

- **Intent Classification Accuracy:** `85.71%`
- **Precision:** `89.52%`
- **Recall:** `85.71%`
- **F1-Score:** `85.33%`
- **Unknown-Query Fallback Rate:** `6.12%`
- **Context & Memory Maintenance:** `PASSED`
- **Multi-Question Handling:** `PASSED`
