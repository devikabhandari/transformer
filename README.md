# Transformer SMS Spam Classification

## Objective
Build a text classification model using a Transformer (BERT) on the SMS Spam Collection dataset to detect spam messages.

## Dataset
The dataset is provided in `spam.csv` and contains two main fields: the message label (`ham` or `spam`) and the message text.

## Libraries used
- pandas
- numpy
- scikit-learn
- torch
- transformers
- datasets
- evaluate
- matplotlib
- seaborn

## Model architecture
The model uses `bert-base-uncased` from Hugging Face Transformers with a sequence classification head.

## Training process
- Load and preprocess the dataset
- Keep only label and text columns
- Convert labels to numeric values (`ham`=0, `spam`=1)
- Split data into train/test with an 80/20 ratio
- Tokenize using `BertTokenizer`
- Build Hugging Face `Dataset` objects
- Train using `Trainer` for 2 epochs

## Results
The notebook evaluates accuracy, precision, recall, and F1 score, and displays a confusion matrix and classification report.

## Deployment options
- FastAPI for serving a model prediction endpoint
- Docker for containerized deployment
- Hugging Face Spaces for an interactive demo
- AWS EC2 for cloud hosting

## Conclusion
This assignment demonstrates building a Transformer-based classifier for SMS spam detection using a standard BERT model and Hugging Face tooling.
