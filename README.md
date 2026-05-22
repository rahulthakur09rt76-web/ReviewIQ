# ReviewIQ

ReviewIQ is an AI-powered review intelligence project for Amazon product reviews. It analyzes review text from the Amazon Fine Food Reviews dataset and summarizes product-level sentiment, aspect performance, example praise/complaints, and a buy recommendation.

The Streamlit app lets a user enter a `ProductId` and inspect review signals for that product without reading every review manually.

## Features

- Product search by Amazon Fine Food Reviews `ProductId`
- Overall positive/negative sentiment summary
- Aspect analysis for quality, price, packaging, and taste/smell
- Example positive and negative reviews
- Product recommendation summary
- Local Streamlit app
- Colab notebook runner for launching the app from GitHub with ngrok

## Dataset

This project uses the Kaggle Amazon Fine Food Reviews dataset:

https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

The Streamlit app expects the CSV at:

```text
data/Reviews.csv
```

The Colab runner downloads this file automatically with `kagglehub`.

## Project Structure

```text
ReviewIQ/
├── main.py
├── README.md
├── requirements.txt
├── data/
│   └── Reviews.csv              # Not committed; created/downloaded locally
├── models/
│   └── model_manager.py
├── notebooks/
│   ├── 01_eda_and_dataset.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_final_report.ipynb
├── src/
│   ├── aspect_extraction.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── model.py
│   ├── preprocessing.py
│   └── train.py
└── streamlit_app/
    ├── app.py
    └── run_all_colab.ipynb
```

## Run In Google Colab

Use the notebook:

```text
streamlit_app/run_all_colab.ipynb
```

Steps:

1. Open Google Colab.
2. Choose `File > Open notebook > GitHub`.
3. Search for `sulejmankanaparii-sys/ReviewIQ`.
4. Open `streamlit_app/run_all_colab.ipynb`.
5. Run the cells in order.
6. Add your ngrok auth token in the `NGROK_AUTHTOKEN` cell.
7. Run the launch cell and open the printed public URL.

The notebook clones the repo, installs dependencies, downloads `Reviews.csv`, starts Streamlit, and exposes the app through ngrok.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/sulejmankanaparii-sys/ReviewIQ.git
cd ReviewIQ
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Kaggle dataset and place `Reviews.csv` at:

```text
data/Reviews.csv
```

Then start the app:

```bash
streamlit run streamlit_app/app.py
```

The app loads a sample of the dataset for faster startup.

## Main Dependencies

- Python
- Streamlit
- pandas, NumPy, scikit-learn
- matplotlib, Plotly
- NLTK
- PyTorch
- TensorFlow / Keras
- Transformers

## Notes

- `data/Reviews.csv` is not included in the repository because it is a large dataset file.
- The Streamlit app currently uses the local aspect extraction logic in `src/aspect_extraction.py`.
- The Colab runner keeps the ngrok token out of the repository; enter it only when running the notebook.
