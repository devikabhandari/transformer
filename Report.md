# Transformer SMS Spam Classification Report

This assignment implements an SMS spam detector using BERT and Hugging Face. The notebook processes the SMS Spam Collection dataset from `spam.csv`, converts labels to binary format, and trains a `bert-base-uncased` classifier.

Key steps:
- Data cleaning and label encoding
- 80/20 train/test split
- Tokenization with `BertTokenizer`
- Training with `Trainer` for 2 epochs
- Evaluation using accuracy, precision, recall, F1, confusion matrix, and classification report

The trained model is saved in the `saved_model` directory.
