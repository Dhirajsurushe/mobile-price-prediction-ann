# Mobile Price Range Prediction with an ANN

Predict one of four mobile-phone price ranges from 20 specifications using a tuned artificial neural network (ANN). The project includes the training notebook, dataset, saved model and scaler, and a Streamlit prediction app.

## Problem and dataset

`Mobile.csv` contains 2,000 phones, 20 input features, and the `price_range` target. The target classes are ordered as Low cost, Medium cost, High cost, and Very High cost. The features describe battery, processing, storage, display, camera, device dimensions, and connectivity.

## Workflow

1. **Clean and encode:** extract numeric values from unit-bearing strings, map Yes/No fields to 1/0, and encode the target in price order. The notebook reports no missing values, no duplicates, and no remaining non-numeric columns after cleaning.
2. **Explore:** plot the class distribution and feature correlations. RAM has the strongest reported correlation with the target (0.917); the next four are battery power (0.201), pixel width (0.166), pixel height (0.149), and internal memory (0.044).
3. **Split and scale:** make a stratified 80/20 train/test split (1,600/400 rows). Fit `StandardScaler` on the training split and transform the test split without fitting on test data. Then split the scaled training data stratified into 1,280 fit and 320 validation rows. As in the notebook, the scaler is fitted before this second split, so it uses statistics from all 1,600 training rows, including the later validation rows.
4. **Tune, train, and evaluate:** use the validation set for hyperparameter selection and early stopping; reserve the test split for final evaluation.

## ANN architecture

The selected model uses three hidden Dense layers with `tanh` activation, dropout, and a four-unit `softmax` output layer:

```mermaid
flowchart LR
    I["20 scaled features"] --> D1["Dense 256 · tanh"]
    D1 --> R1["Dropout 0.0"]
    R1 --> D2["Dense 32 · tanh"]
    D2 --> R2["Dropout 0.2"]
    R2 --> D3["Dense 64 · tanh"]
    D3 --> R3["Dropout 0.1"]
    R3 --> O["Dense 4 · softmax"]
    O --> C["Price range probabilities"]
```

### Modeling choices

- **Softmax** produces a probability distribution across the four mutually exclusive price classes.
- **Sparse categorical crossentropy** is suitable for the notebook's integer-encoded class labels, without requiring one-hot targets.
- **Adam** adapts parameter updates using gradient history, making it a practical optimizer for neural-network training; the notebook also tunes its learning rate and selected `0.0001`.
- **Dropout** was tuned per hidden layer as a regularization choice. The selected rates are 0.0, 0.2, and 0.1.
- **Early stopping** monitors validation loss, stops after 15 epochs without improvement, and restores the best weights to limit overfitting.

## Hyperparameter tuning

Keras Tuner `RandomSearch` optimized `val_accuracy` over 15 trials with seed 42. Each trial allowed up to 60 epochs with batch size 32 and early stopping. The selected configuration uses `tanh`, three hidden layers (256, 32, and 64 units), dropout rates 0.0/0.2/0.1, and learning rate 0.0001. The final model was trained for up to 200 epochs with batch size 32 and the same early-stopping callback.

## Test results

On the held-out 400-row test set, the notebook reports:

| Metric | Score |
| --- | ---: |
| Accuracy | 0.9725 |
| Weighted precision | 0.9727 |
| Weighted recall | 0.9725 |
| Weighted F1 | 0.9725 |

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Low cost | 0.99 | 0.98 | 0.98 | 100 |
| Medium cost | 0.97 | 0.97 | 0.97 | 100 |
| High cost | 0.95 | 0.97 | 0.96 | 100 |
| Very High cost | 0.98 | 0.97 | 0.97 | 100 |

The confusion matrix below is the plot embedded in the notebook's existing test-evaluation output.

![Confusion matrix from the notebook test evaluation](confusion_matrix.png)

## Installation and use

Use Python 3.12 from this project directory:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter notebook mobile_price_ann.ipynb
```

Open the notebook and run its cells to inspect the workflow. Executing the training and artifact-saving cells trains the model and writes `mobile_price_ann_tuned.keras` and `scaler.pkl`.

### Run the Streamlit app

```bash
streamlit run app.py
```

Enter the 20 specifications in the browser app and select **Predict Price Range**. The app loads the saved model and scaler from this folder; run the notebook's training and save cells first if those artifacts are missing.
