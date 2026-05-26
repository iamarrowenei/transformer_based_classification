# Transformer-based Text Classification (IMDB Sentiment)

This project implements and evaluates basic and advanced Transformer models for binary text classification using the IMDB movie reviews dataset. The goal is to gain hands-on experience with attention mechanisms and positional encoding in modern Transformer architectures, and to compare their performance on sentiment classification.

Files
- `code.ipynb`: Main implementation notebook that contains data loading, preprocessing, model definitions (basic and advanced Transformer), training, evaluation, and visualizations.

Project goal
- Develop and evaluate two neural network architectures (basic and advanced Transformer models) for binary sentiment classification on the IMDB dataset.
- Compare models using accuracy, precision, recall, F1-score, and AUC-ROC.

Dataset
- IMDB movie reviews (50,000 reviews total; 25k train, 25k test)
- Binary labels: 0 = Negative, 1 = Positive

Reference links
- Keras Transformer classification example: https://keras.io/examples/nlp/text_classification_with_transformer/
- Keras MultiHeadAttention docs: https://keras.io/2/api/layers/attention_layers/multi_head_attention/

Tasks (what `code.ipynb` covers)

1) Utilise Libraries/Dataset
   - Import required libraries: TensorFlow, datasets, Keras, pandas, Matplotlib, seaborn, scikit-learn, etc.
   - Load the IMDB dataset using `load_dataset("imdb")`.
   - Convert dataset splits to pandas DataFrames and print sample sizes.

2) Data Processing and Exploration
   - Produce two EDA visualisations (e.g., review length distribution and class distribution).
   - Check for missing values and basic data quality.
   - Normalize and tokenize text; pad sequences to consistent length.
   - Use Keras Tokenizer or TextVectorization (maxlen=256 recommended).
   - Create training and testing datasets.

3) Construct a basic Transformer model
   - Build a simple Transformer-based classifier with layers such as Embedding, TransformerEncoder, GlobalAveragePooling1D, and Dense output.

4) Train the basic model
   - Train for 5 epochs using `binary_crossentropy` loss and appropriate optimizer.

5) Display model architecture and training progress
   - Print model summary and plot training/validation accuracy and loss curves.

6) Construct an advanced Transformer model
   - Implement a custom positional encoding layer.
   - Use a Transformer block with MultiHeadAttention (num_heads ≥ 4), layer normalization, feed-forward network, and Dropout.

7) Train the advanced model
   - Train and record the training history for the enhanced model.

8) Display model architecture and training progress
   - Print model summary and plot training/validation accuracy and loss curves for the advanced model.

9) Compare training and validation results for each model
   - Evaluate both models on the test set and compute: Accuracy, Precision, Recall, F1-score, and AUC-ROC.
   - Summarize and interpret results.

Installation and setup

This project uses Python and Jupyter Notebook. Recommended setup steps (macOS zsh shell):

1. Create and activate a virtual environment (optional but recommended):

```bash
# create venv
python3 -m venv .venv
source .venv/bin/activate
```

2. Install required packages (example list):

```bash
pip install --upgrade pip
pip install tensorflow datasets pandas matplotlib seaborn scikit-learn jupyterlab
```

Running the notebook

- Open JupyterLab or Jupyter Notebook and run `code.ipynb`.
- The notebook is structured to run sequentially from data loading to final evaluation. Training the models may take time depending on CPU/GPU availability. Using a GPU is recommended for faster training.

Evaluation and metrics

- Primary metrics: Accuracy, Precision, Recall, F1-score
- Secondary: AUC-ROC (to measure ranking performance)
- Use scikit-learn functions: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, and `roc_auc_score` for evaluation on the test set.
