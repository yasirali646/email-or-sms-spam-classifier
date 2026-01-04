# Email / SMS Spam Classifier

A machine learning project that classifies emails and SMS messages as spam or not spam (ham) using Natural Language Processing (NLP) techniques and a Multinomial Naive Bayes classifier.

## Features

- **Text Preprocessing**: Cleans and transforms input text by converting to lowercase, tokenizing, removing stopwords, punctuation, and applying stemming.
- **Model Training**: Uses TF-IDF vectorization and Multinomial Naive Bayes for classification.
- **Web Application**: Interactive Streamlit app for real-time spam detection.
- **Exploratory Data Analysis**: Includes visualizations and analysis of the dataset.

## Dataset

The project uses the SMS Spam Collection dataset (`spam.csv`), which contains labeled SMS messages categorized as spam or ham.

- **Source**: UCI Machine Learning Repository
- **Size**: Approximately 5,574 messages
- **Classes**: Spam (13.4%), Ham (86.6%)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/email-or-sms-spam-classifier.git
   cd email-or-sms-spam-classifier
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   Or using the project configuration:
   ```bash
   pip install -e .
   ```

## Usage

### Training the Model

Run the Jupyter notebook to train the model:

```bash
jupyter notebook main.ipynb
```

This will:
- Load and preprocess the data
- Perform exploratory data analysis
- Train the Multinomial Naive Bayes model
- Save the trained model and vectorizer as `model.pkl` and `vectorizer.pkl`

### Running the Web App

After training, launch the Streamlit application:

```bash
streamlit run main.py
```

Open your browser to `http://localhost:8501` and enter text to classify.

### Using the Classifier Programmatically

```python
from helper import transform_text
import pickle

# Load model and vectorizer
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# Preprocess text
text = "Your input text here"
transformed = transform_text(text)

# Vectorize and predict
vectors = vectorizer.transform([transformed])
prediction = model.predict(vectors)[0]

print("Spam" if prediction == 1 else "Not Spam")
```

## Project Structure

```
├── main.ipynb          # Jupyter notebook for EDA and model training
├── main.py             # Streamlit web application
├── helper.py           # Text preprocessing utilities
├── spam.csv            # Dataset
├── pyproject.toml      # Project configuration and dependencies
├── README.md           # This file
├── model.pkl           # Trained model (generated)
├── vectorizer.pkl      # TF-IDF vectorizer (generated)
└── __pycache__/        # Python cache files
```

## Dependencies

- Python >= 3.12
- numpy
- pandas
- scikit-learn
- nltk
- matplotlib
- seaborn
- wordcloud
- streamlit
- ipykernel

## Model Details

- **Vectorizer**: TF-IDF with max_features=3000
- **Classifier**: Multinomial Naive Bayes
- **Preprocessing**: Lowercasing, tokenization, stopword removal, stemming (Porter Stemmer)
- **Evaluation Metrics**:
  - Accuracy: ~97%
  - Precision: High for spam detection

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Dataset from UCI Machine Learning Repository
- Inspired by various NLP tutorials and spam classification projects