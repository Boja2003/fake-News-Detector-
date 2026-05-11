# Fake News Detector using NLP

## Overview

Fake news and misinformation are major issues in today’s digital world.  
This project builds a machine learning system capable of classifying news articles as **Fake** or **Real** using Natural Language Processing.

The MVP includes:
- Text preprocessing
- TF-IDF vectorization
- Logistic Regression baseline model
- Model evaluation
- Streamlit web application

## Project Structure

```bash
fake-news-detector/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── baseline/
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── train_baseline.py
│   └── predict.py
│
├── requirements.txt
└── README.md

Due to GitHub file size limitations, the raw datasets are not included in the repository.

Please download:
- Fake.csv
- True.csv

And place them inside:

data/raw/