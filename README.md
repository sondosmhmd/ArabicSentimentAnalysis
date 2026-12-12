# ArabicSentimentAnalysis

Deep Learning course project. We re-implement the model of

> Glenn, A., LaCasse, P., Cox, B. (2023). *Emotion classification of Indonesian Tweets using Bidirectional LSTM.* Neural Computing and Applications, 35, 9567-9578. https://doi.org/10.1007/s00521-022-08186-1

and apply it to a different dataset of the same task: emotion classification of **Arabic tweets** (7 classes) instead of Indonesian tweets (5 classes).

**Team:** 12 | **Faculty Capital University - Computer science and artificial intelligence / course:** Neural Networks and Deep Learning

---

## What the project does

- Implements the paper's four recurrent models in PyTorch with explicit LSTM/GRU loops: **LSTM, GRU, BiLSTM and 2-layer stacked BiLSTM**.
- Trains each one with two pretrained embeddings (8 runs): **FastText** (Common Crawl `cc.ar.300`, reduced to 100-d with PCA) and **Word2Vec** (AraVec Twitter, 300-d).
- Trains a simple course baseline (**MLP on averaged embeddings**) and traditional baselines (**Logistic Regression, SVM, Random Forest**) on the same split.
- Reports accuracy, per-class precision / recall / F1, confusion matrices and training curves.

## Model (same as the paper, except where noted)

Embedding (trainable) -> Spatial Dropout 0.2 -> BiLSTM (256 units per direction, input dropout 0.2, recurrent dropout 0.2) -> Global Max Pooling -> Dropout 0.5 -> FC 512 (ReLU) -> Dropout 0.5 -> FC 256 (ReLU) -> FC 7 -> Softmax.

Training: RMSprop (lr 0.001, rho 0.9), batch size 64, 20 epochs, cross-entropy loss, seed 42. The epoch with the best validation accuracy is kept.


Differences from the paper: Arabic data and 7 classes, different embeddings (the paper's are Indonesian), sequence length 34 instead of 64, a single stratified train/validation/test split instead of 10-fold cross-validation, emojis and hashtags removed, PyTorch instead of Keras. These are explained in the report.

## Dataset

- **Name / source:** Emotional-Tone-Dataset
- **Link:** https://github.com/amrmalkhatib/Emotional-Tone/blob/master/Emotional-Tone-Dataset.csv
- **File:** `Emotional-Tone-Dataset.xlsx` (columns `ID`, `TWEET`, `LABEL`). The report links the original CSV on GitHub; make sure the link and file type here are consistent.
- After removing the "none" class, empty texts, duplicates and conflicting labels: **8,367 tweets, 7 classes** (anger, joy, sadness, love, fear, surprise, sympathy).
- Split (stratified, seed 42): **5,856 train / 1,255 validation / 1,256 test**.

## Embeddings
- For FastText https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz
- For word2vec (AraVec)
  https://github.com/bakrianoo/aravec
  AraVec 2.0 
  Twitter-Skipgram 300d


## Results

Test set (used once, at the end):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| BiLSTM + FastText (our implementation of the paper's model) | 67.04% | 0.674 |
| MLP baseline + FastText | 62.58% | 0.622 |
| Paper: BiLSTM + FastText (Indonesian, 5 classes, 10-fold CV validation) | 70.71% | not reported |

The paper's figure is a cross-validation validation accuracy on a different dataset with 5 classes, so it is indicative only.

Best validation accuracy of all neural runs (single split, best of 20 epochs):

| Model | FastText | Word2Vec (AraVec) |
|---|---|---|
| LSTM 512 | 66.93 | 70.76 |
| GRU 512 | 68.69 | 72.35 |
| BiLSTM 256/dir | 68.76 | 72.19 |
| 2xBiLSTM 256/dir | 66.69 | 70.76 |

Figures (training curves, confusion matrices) are saved in `artifacts/`.

## Repository structure

```
.
├── FinalProjectNN.ipynb            # full pipeline: data, preprocessing, models, training, evaluation
├── app.py                          # Streamlit demo app (GRU 512 + AraVec)
├── Emotional-Tone-Dataset.xlsx     # dataset
├── cc.ar.300.vec                   # FastText Embeddings
├── aravec/                         # Word2Vec Embeddings
       tweets_sg_300
       tweets_sg_300.trainables.syn1neg.npy
       tweets_sg_300.wv.vectors.npy
├── Deliverables/                    
        Report.pdf
        Presentation.pptx
        block_diagrams_comparison.png
├── artifacts/                      # figures, result tables, demo model files
├── requirements.txt
└── README.md
```

Large files are **not** in the repository (see below): `cc.ar.300.vec` and the `aravec/` folder.

## How to run

**1. Install**

```bash
git clone https://github.com/sondosmhmd/ArabicSentimentAnalysis
cd ArabicSentimentAnalysis
python -m venv venv
# Windows: venv\Scripts\activate      Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

The notebook was run with Python 3.13 and PyTorch 2.7 on a CUDA GPU. It also runs on CPU, but the manual recurrent loops make training slow.

**2. Download the embeddings** (not included because of their size) and put them in the project folder:

- FastText `cc.ar.300`: https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz
  Unzip it so that the file `cc.ar.300.vec` is next to the notebook.
- AraVec Twitter SkipGram 300-d: https://bakrianoo.ewr1.vultrobjects.com/aravec/full_uni_sg_300_twitter.zip
  Unzip it into a folder named `aravec/`.

The NLTK Arabic stop-word list is downloaded automatically on the first run.

**3. Run the notebook**

Open `FinalProjectNN.ipynb` and run all cells from top to bottom (Kernel -> Restart & Run All). Seeds are fixed (42). The eight neural runs take the longest. Figures and tables are written to `artifacts/`.

**4. Run the demo app (optional)**

```bash
python -m streamlit run app.py
```

The app is a Streamlit page. It loads `best_model.pt`, `vocab.pkl`, `label_encoder.pkl`, `meta.json` and `emb_w2v.pt` from `artifacts/`, which are written by the last cells of the notebook, so run the notebook first (`emb_w2v.pt` is not stored in the repository, see `.gitignore`).

The demo serves the model with the best validation accuracy, **GRU 512 + Word2Vec (AraVec)**, 72.35% on the validation set. It is not the BiLSTM + FastText model reported in the Results table, which is our implementation of the paper's main model. Type an Arabic tweet to get the predicted emotion and the probability of each class.



## References

- Glenn, LaCasse, Cox (2023), the paper re-implemented here (link above).
- Saputri, Mahendra, Adriani (2018). *Emotion Classification on Indonesian Twitter Dataset.* IALP 2018.
- Grave et al. (2018). *Learning Word Vectors for 157 Languages* (FastText `cc.ar.300`).
- Soliman, Eissa, El-Beltagy (2017). *AraVec: A set of Arabic Word Embedding Models for use in Arabic NLP.*
- Semeniuta, Severyn, Barth (2016). *Recurrent Dropout without Memory Loss.*

Libraries: PyTorch, scikit-learn, gensim, NLTK, pandas, matplotlib.
