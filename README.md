# TMF Project: Text Classification End-to-End00

This repository is a complete NLP text classification project for classroom defense, covering:

- data preparation and preprocessing
- baseline model training (RandomForest, FastText)
- deep learning model training (BERT)
- model compression (quantization, distillation, pruning)
- API deployment (Flask)
- interactive demo (Streamlit)

## 1. Repository Structure

```text
.
├── 00-test/                # Flask basic demos and static resources
├── 01-data/                # datasets, labels, stopwords, saved models and outputs
├── 02-rf/                  # RandomForest baseline: train/test/predict/API/UI
├── 03-fasttext/            # FastText baseline: train/predict/API/UI
├── 04-bert/                # BERT fine-tuning: train/predict/quantization/API/UI
├── 05-llm/                 # LLM prompt engineering classification examples
├── 06-bert_distill/        # BERT distillation and quantization
└── 07-bert_pruning/        # BERT pruning and quantization
```

## 2. Environment Setup

Recommended:

- OS: Windows 10/11
- Python: 3.10 (recommended range: 3.9-3.11)

Create and activate virtual environment:

```powershell
cd D:\tmf_project\02-code\tmf_project
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## 3. Data Description

Main data directory: `01-data/`

- raw split files: `train.txt`, `dev.txt`, `test.txt`
- label file: `class.txt`
- preprocessing outputs: `process_train.csv`, `process_dev.csv`, `process_test.csv`
- stopwords: `stopwords.txt`
- pretrained model folder: `bert-base-chinese/`

Data format (txt):

- each line: `text\tlabel`

## 4. Training and Evaluation

The defense guideline suggests key scripts like `train.py` and `inference.py/predict.py`.
In this repository, those roles are implemented by model-specific scripts:

- training entry equivalents:
  - `02-rf/rf_train.py`
  - `03-fasttext/fasttext_word_1_default.py` / `03-fasttext/fasttext_char_1_default.py`
  - `04-bert/bert_train.py`
  - `06-bert_distill/bert_train.py`, `06-bert_distill/student_train.py`
  - `07-bert_pruning/bert_train.py`, `07-bert_pruning/bert_pruning.py`
- inference entry equivalents:
  - `02-rf/rf_predict_fun.py`
  - `03-fasttext/ft_predict_fun.py`
  - `04-bert/bert_predict_fun.py`
  - `06-bert_distill/bert_predict_fun.py`
  - `07-bert_pruning/bert_predict_fun.py`

### 4.1 RandomForest Baseline

```powershell
cd D:\tmf_project\02-code\tmf_project\02-rf
python rf_train.py
python rf_test.py
```

### 4.2 FastText Baseline

```powershell
cd D:\tmf_project\02-code\tmf_project\03-fasttext
python data_preprocess.py
python fasttext_word_1_default.py
```

### 4.3 BERT Fine-tuning

```powershell
cd D:\tmf_project\02-code\tmf_project\04-bert
python bert_train.py
```

Evaluation metrics used in the project include:

- Accuracy
- Precision / Recall
- Macro-F1

## 5. Model Compression

- quantization: `04-bert/bert_quantization.py`, `06-bert_distill/bert_quantization.py`, `07-bert_pruning/bert_quantization.py`
- distillation: `06-bert_distill/student_train.py`
- pruning: `07-bert_pruning/bert_pruning.py`

## 6. Deployment and Demo

### 6.1 Flask API

Example (BERT):

```powershell
cd D:\tmf_project\02-code\tmf_project\04-bert
python api_flask_server.py
```

Then test with:

```powershell
python api_test.py
```

### 6.2 Streamlit Demo

Example (BERT):

```powershell
cd D:\tmf_project\02-code\tmf_project\04-bert
streamlit run app_streamlit.py
```

## 7. Defense Checklist Mapping

This repository provides the required materials for defense:

- reproducible code with clear structure
- environment setup and dependency list (`requirements.txt`)
- training, evaluation, and inference scripts
- API deployment and web demo

## 8. Notes

- Please adjust paths in `config.py` files if your local root path differs.
- If CUDA is unavailable, install CPU-only PyTorch according to official instructions.
- `fasttext-wheel` is used in requirements for easier installation on Windows.
