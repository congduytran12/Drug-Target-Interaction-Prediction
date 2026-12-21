# Drug-Target Interaction Prediction

[![lint](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml)

A web application for predicting binding affinity (pKd) between drugs and protein targets: a small neural network on Morgan fingerprints and protein k-mer frequencies, trained on BindingDB_Kd.

**Live demo:** https://huggingface.co/spaces/congduytran12/ml-demos (Drug-target affinity tab; free shared hardware, so the first request may be slow).

## Overview

This project implements a Drug-Target Interaction (DTI) prediction system that predicts the binding affinity between drug molecules (SMILES notation) and protein targets (amino acid sequences). The deployed model is an MLP on a Morgan count fingerprint of the drug and amino-acid, dipeptide and conjoint-triad frequencies of the protein, trained on the BindingDB_Kd dataset and served by a Flask web application. It replaced the earlier DeepPurpose Transformer + CNN model, which was less accurate on the random split (see Evaluation).

## Features

- **Model**: MLP (2831 inputs, hidden 1024-512-128) on frozen features: Morgan count fingerprint (radius 2, 2048 bits) + protein k-mer frequencies. Weights and test metrics in `DTI_MLP/`
- **Light to serve**: needs only PyTorch, RDKit and NumPy at run time; a prediction takes milliseconds on a CPU
- **Web Interface**: User-friendly Flask-based web application
- **REST API**: JSON-based API endpoint for programmatic access
- **Batch prediction**: up to 200 drug-target pairs per request as JSON or CSV (`POST /predict_batch`)
- **Docker Support**: Containerized deployment with health checks
- **pKd Output**: Predicts pKd = 9 - log10(Kd in nM) (higher means tighter binding) and the matching Kd in nM

## Technology Stack

- **Backend**: Flask 
- **Deep Learning**: PyTorch, RDKit (DeepPurpose only for the older `train_logkd.py`)
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Deployment**: Gunicorn, Docker

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager
- (Optional) Docker for containerized deployment

### Local Setup

1. **Clone the repository**
```bash
git clone https://github.com/congduytran12/Drug-Target-Interaction-Prediction
cd Drug-Target-Interaction-Prediction
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Ensure model files are present**
   - The trained model should be in the `DTI_MLP/` directory (`model.pt`, or its `model.pt.part*` pieces)
   - If not available, train it with `python train_mlp.py` (see Training section)

### Docker Setup

1. **Build the Docker image**
```bash
docker build -t dti-prediction .
```

2. **Run the container**
```bash
docker run -p 5000:5000 dti-prediction
```

3. **Pull and run the container from Docker Hub (Recommended)**
```bash
docker run -p 5000:5000 congduytran12/dti-prediction
```
Click on http://localhost:5000 after running the below command to open the application. (The `congduytran12/dti-prediction` image on Docker Hub is built from the previous version; rebuild and push it to publish the MLP model.)

## Training the Model

The deployed model in `DTI_MLP/` is trained with `train_mlp.py` (needs `BindingDB.csv` and `pip install -r requirements-train.txt`; a few minutes on a CPU, no GPU needed):

```bash
python train_mlp.py            # saves DTI_MLP/model.pt and DTI_MLP/metrics.json
python train_mlp.py --smoke    # 2500 pairs, 3 epochs, saves to DTI_MLP_smoke/
```

`dti_mlp.py` holds the features, the network and the `Predictor` class that `app.py` loads, so training and serving compute the features identically.

The committed weights are stored as `DTI_MLP/model.pt.part00` to `part03` (the file is 13.9 MB; it was split with `split -b 3500000 -d model.pt model.pt.part` so it could be uploaded from a browser). `Predictor` joins the parts when `model.pt` is absent, so you do not need to do anything; a freshly trained `model.pt` takes precedence.

The first version of this project used a `train.py` that min-max scaled raw Kd to 0-100 and reported no test metrics; it was removed. The one useful part, downloading BindingDB_Kd from TDC and writing `BindingDB.csv`, now lives in `prepare_data.py` (`python prepare_data.py`; the repository already contains the snapshot). The DeepPurpose model that was deployed before can still be retrained with `train_logkd.py` (needs an NVIDIA GPU, writes to `DTI_Model_logkd/`); its weights were removed from the repository (they are in the git history) and `app.py` does not use them.

### Training Configuration

- **Drug features**: Morgan count fingerprint, radius 2, 2048 bits, log(1 + count)
- **Protein features**: amino-acid composition (20) + dipeptide composition (400) + conjoint triad (343) + log length
- **Network**: 2831 -> 1024 -> 512 -> 128 -> 1, ReLU, dropout 0.3; the output is added to the mean training pKd; inputs standardised and clipped to +-5
- **Loss / optimiser**: mean squared error on pKd (censored labels treated as measurements, see below), AdamW, learning rate 5e-4, weight decay 1e-2, batch 512
- **Epochs**: up to 40, early stopping on validation RMSE (patience 8)
- **Data split**: random split of drug-target pairs, 70% train, 10% validation, 20% test (seed 1)

The training process:
1. `prepare_data.py` downloads BindingDB_Kd from TDC (Therapeutics Data Commons) and harmonizes affinity values with max_affinity (already done in `BindingDB.csv`)
2. `train_mlp.py` filters Kd to 0.001-1,000,000 nM, converts it to pKd and averages duplicated drug-target pairs
3. Trains the model and saves it to `DTI_MLP/` together with the test metrics (`metrics.json`)

## Usage

### Running the Web Application

```bash
python app.py
```

The application will be available at `http://localhost:5000`

### Web Interface

1. Navigate to `http://localhost:5000`
2. Enter:
   - **Drug SMILES**: The SMILES representation of the drug molecule
   - **Protein Sequence**: The amino acid sequence of the target protein
3. Click "Predict" to get the binding affinity prediction

**Example Input:**
- Drug SMILES: `CC(C)CC1=CC=C(C=C1)C(C)C(O)=O`
- Protein Sequence: `MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK`

### REST API

**Endpoint**: `POST /predict_api`

**Request Format:**
```json
{
  "drug": "DRUG_SMILES_STRING",
  "target": "PROTEIN_SEQUENCE_STRING"
}
```

**Example using cURL:**
```bash
curl -X POST http://localhost:5000/predict_api \
  -H "Content-Type: application/json" \
  -d '{"drug": "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O", "target": "MSKGEELFTGVVPILVEL..."}'
```

**Response:** `{"binding_affinity": 7.08, "kd_nM": 83.8}` for the example above (a pair with no real interaction: see Limitations), where `binding_affinity` is the predicted pKd (higher means tighter binding) and `kd_nM` the corresponding Kd in nM (`10 ** (9 - pKd)`). Earlier versions returned a 0-100 score under the same key. Invalid input returns HTTP 400 with `{"error": "..."}`. The SMILES string must parse with RDKit, and the protein sequence must use only the 20 standard amino-acid letters.

**Batch prediction**: `POST /predict_batch` scores up to 200 pairs in one request. Send JSON,

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"pairs": [{"drug": "CC(=O)Oc1ccccc1C(=O)O", "target": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"}]}'
```

and the reply is `{"results": [{"drug": ..., "target": ..., "pKd": ..., "Kd_nM": ..., "error": null}, ...]}`. Or send a CSV with the columns `drug` (or `smiles`) and `target` (or `protein`, `sequence`) and the header `Content-Type: text/csv` (`curl --data-binary @pairs.csv -H "Content-Type: text/csv" ...`) and the reply is a CSV with the same columns. A pair that fails validation gets its own `error` and no prediction; the other pairs are still predicted. More than 200 pairs, or a request that is not in one of these two formats, returns HTTP 400. The combined [ml-demos Space](https://huggingface.co/spaces/congduytran12/ml-demos) has the same feature as a CSV upload.

## Evaluation

`notebooks/dti_logkd_colab.ipynb` (or `notebooks/dti_logkd_local.py` on a local NVIDIA GPU) retrains the same architecture and hyperparameters to predict **pKd = 9 - log10(Kd in nM)** and tests it on three splits of `BindingDB.csv` (70% train / 10% validation / 20% test, seed 1, 30 epochs, one run each). In the cold splits no test drug (or protein) appears in training or validation.

RMSE is in pKd units (1.0 = a 10x error in Kd); CI is the concordance index (0.5 = chance). Each split also lists two baselines that use no model: the training mean, and the training mean of the protein (or, for cold target, the drug) the test pair belongs to.

| Split | Method | RMSE | Pearson | Spearman | CI |
|---|---|---|---|---|---|
| random (8,375 test pairs) | **DeepPurpose** | **0.82** | **0.79** | **0.73** | **0.82** |
| | protein mean | 1.05 | 0.62 | 0.54 | 0.73 |
| | training mean | 1.34 | - | - | 0.50 |
| cold drug (8,978) | DeepPurpose | 1.22 | 0.50 | 0.47 | 0.70 |
| | protein mean | **1.09** | **0.58** | **0.51** | **0.71** |
| | training mean | 1.33 | - | - | 0.50 |
| cold target (7,764) | **DeepPurpose** | **1.19** | **0.56** | **0.51** | **0.72** |
| | drug mean | 1.19 | 0.53 | 0.48 | 0.70 |
| | training mean | 1.40 | - | - | 0.50 |

What this shows:
- The random split is optimistic. On pairs whose drug and protein were both seen in training the model clearly beats the baselines, but the error grows by about 0.4 pKd units when the drug or the protein is new.
- On unseen drugs the model does not beat the per-protein average. On unseen proteins it only matches the per-drug average (RMSE 1.19 for both). Most of its accuracy on the random split therefore comes from drugs and proteins it has already seen.
- These are single runs with one seed; differences of a few hundredths are within noise.

### Features, censored labels and seeds

`dti_improve.py` (run on Colab with `notebooks/dti_improve_colab.ipynb`) tests cheaper models than DeepPurpose: frozen features and a small MLP, so every setting can be run for **5 seeds** (each seed changes the split and the initialisation) and reported as mean ± standard deviation. Same data, same 70/10/20 splits (random, cold drug, cold target) and same pKd target as above.

- **Features.** Drug: Morgan count fingerprint (radius 2, 2048 bits), with RDKit 2D descriptors added in some variants, or ChemBERTa embeddings. Protein: amino-acid, dipeptide and conjoint-triad frequencies (k-mer), or ESM-2 (35M) embeddings.
- **Censored labels.** 47.4% of the 41,874 pairs sit exactly at pKd 5 (Kd = 10 uM), where BindingDB reports "> 10000": the value is a limit, not a measurement. Three treatments: `mse` (take it as a measurement), `censored` (a pair at pKd 5 only has to be predicted at or below 5: loss = relu(pred - 5)^2), `drop` (leave those pairs out of training).

RMSE in pKd units on all test pairs (mean ± sd over 5 seeds; lower is better). The last row is the baseline of the section above (training mean of the protein for random and cold drug, of the drug for cold target):

| Features / loss | Random | Cold drug | Cold target |
|---|---|---|---|
| Morgan + k-mer, mse | **0.661 ± 0.007** | 1.040 ± 0.083 | 1.188 ± 0.063 |
| Morgan + k-mer, censored | 0.710 ± 0.017 | 1.049 ± 0.076 | 1.202 ± 0.066 |
| Morgan + k-mer, drop | 1.029 ± 0.015 | 1.194 ± 0.070 | 1.447 ± 0.025 |
| Morgan + descriptors + k-mer, censored | 0.703 ± 0.013 | **1.036 ± 0.066** | 1.194 ± 0.060 |
| Morgan + descriptors + ESM-2, mse | 0.694 ± 0.008 | 1.079 ± 0.096 | 1.174 ± 0.056 |
| Morgan + descriptors + ESM-2, censored | 0.720 ± 0.009 | 1.039 ± 0.056 | 1.175 ± 0.054 |
| ChemBERTa + ESM-2, censored | 0.740 ± 0.006 | 1.080 ± 0.105 | 1.175 ± 0.061 |
| Morgan + descriptors + ChemBERTa + ESM-2, censored | 0.728 ± 0.009 | 1.089 ± 0.055 | **1.163 ± 0.058** |
| Mean baseline | 1.060 ± 0.009 | 1.065 ± 0.104 | 1.208 ± 0.055 |

For comparison, the DeepPurpose model above has RMSE 0.82 (random), 1.22 (cold drug) and 1.19 (cold target), from one run each.

**Deployed model.** `app.py` serves the first row, Morgan + k-mer with `mse`, as saved by `train_mlp.py` (seed 1, random split, 8,375 test pairs): RMSE 0.652, Pearson 0.874, Spearman 0.808, CI 0.872 (`DTI_MLP/metrics.json`), against RMSE 0.82 and Pearson 0.79 for the DeepPurpose model it replaced. On measured (non-censored) pairs only: RMSE 0.852, Pearson 0.827. On unseen drugs or proteins it is no better than the DeepPurpose model: about 1.04 and 1.19 RMSE, the same as the per-protein / per-drug averages.

Censored-label treatments on the random split (Morgan + k-mer):

| Loss | RMSE, all pairs | RMSE, measured pairs only | Pearson | Censored pairs predicted at or below 5.5 |
|---|---|---|---|---|
| mse | 0.661 ± 0.007 | 0.870 ± 0.008 | 0.871 ± 0.003 | 95.1% |
| censored | 0.710 ± 0.017 | 0.874 ± 0.007 | 0.861 ± 0.003 | 94.1% |
| drop | 1.029 ± 0.015 | 0.841 ± 0.012 | 0.737 ± 0.009 | 14.6% |

What this shows:
- Most of the gain over DeepPurpose comes from the model, not from the features: a plain MLP on fingerprints and k-mer frequencies reaches RMSE 0.66 on the random split and about 1.04 on cold drug, and it trains in seconds.
- On the cold splits the spread between seeds (0.05 to 0.10) is as large as the differences between feature sets. Pretrained ESM-2 and ChemBERTa embeddings, RDKit descriptors and the censored loss do not give a reliable improvement there; on the random split they are slightly worse.
- Unseen drugs are still no better than the per-protein average (1.04 against 1.065 ± 0.104), and unseen proteins only about 0.02 to 0.04 under the per-drug average. This matches the single-run result above.
- Dropping the censored pairs gives the lowest error on measured values (0.841), but the model then predicts a strong binder for almost every weak one (only 14.6% of them are predicted at or below 5.5), so it is useless for telling binders from non-binders. The censored loss keeps the accuracy on measured values of plain `mse`, but it does not improve the all-pairs RMSE either, because the test labels at pKd 5 are scored as if they were exact.

## Limitations

- The deployed model was trained on a random 70/10/20 split of drug-target pairs (test RMSE 0.65 pKd, Pearson 0.87). For drugs or proteins that are not in BindingDB the error is larger (about 1.0 to 1.2 pKd in the cold splits above), and there the model does not beat a per-protein or per-drug average. Treat predictions for new molecules as a rough ranking.
- The model sees the drug and the protein through separate features and has no interaction layer, so a large part of its accuracy comes from knowing how strongly each drug and each protein binds on average. A pair that does not interact at all can still get a high score: the README example (ibuprofen and GFP) is predicted at pKd 7.08, and a few random proteins get pKd above 7 for ibuprofen even though the mean over 40 random proteins is 5.5. Do not read a single prediction as evidence that a drug binds a protein.
- 47% of the BindingDB Kd values are censored at 10 uM (pKd 5), which pulls predictions toward that value. Treating them differently in the loss (see above) did not remove the effect, and the deployed model uses plain `mse`.

## Project Structure

```
Drug-Target-Interaction-Prediction/
├── app.py                  # Flask web application
├── batch.py               # Reads and writes the CSV files of batch prediction (also used by the Hugging Face demo)
├── tests/                 # pytest: batch logic and web API (the model is replaced by a stand-in)
├── dti_mlp.py             # Features, network and Predictor shared by app.py and the training scripts
├── train_mlp.py           # Trains the deployed model (writes DTI_MLP/)
├── prepare_data.py        # Downloads BindingDB_Kd from TDC and writes BindingDB.csv
├── train_logkd.py         # Training script for the earlier DeepPurpose pKd model
├── dti_improve.py         # Feature, censored-label and multi-seed experiments (frozen features + MLP)
├── requirements.txt       # Run-time dependencies (web app)
├── requirements-train.txt # Extra dependencies for training and experiments
├── Dockerfile            # Docker configuration
├── BindingDB.csv         # Dataset snapshot (written by prepare_data.py, read by the training and evaluation scripts)
├── DTI_MLP/              # Deployed model (loaded by app.py)
│   ├── model.pt.part00-03   # model.pt split into 4 parts
│   └── metrics.json
├── data/                 # TDC download cache (created by prepare_data.py, not committed)
├── notebooks/            # cold-split evaluation (Colab notebook + local GPU script) and the Colab notebook for dti_improve.py
├── static/               # Static web assets
│   └── css/
│       └── style.css
└── templates/            # HTML templates
    └── index.html
```

## Model Architecture

The deployed model is a feed-forward network on frozen features (`dti_mlp.py`):

1. **Drug features**: Morgan count fingerprint of the SMILES (RDKit, radius 2, 2048 bits, log(1 + count)).
2. **Protein features**: amino-acid composition, dipeptide composition and conjoint-triad frequencies of the sequence, plus the log length (764 values).
3. **Regressor**: the two vectors are concatenated (2831 values), standardised, and passed through 1024 -> 512 -> 128 -> 1 with ReLU and dropout 0.3. The output plus the mean training pKd is the predicted pKd (9 - log10 of Kd in nM).

The earlier model (DeepPurpose Transformer drug encoder + CNN protein encoder, 1024-1024-512 head, trained by `train_logkd.py`) is the baseline in the Evaluation tables.

## Dataset

The model is trained on **BindingDB_Kd** dataset from Therapeutics Data Commons (TDC):
- Contains drug-target pairs with experimentally measured dissociation constants (Kd)
- Harmonized affinity values for consistency
- Filtered to include biologically relevant ranges

## Configuration

### Environment Variables (Docker)
- `FLASK_APP`: app.py
- `FLASK_ENV`: production
- `PYTHONDONTWRITEBYTECODE`: 1
- `PYTHONUNBUFFERED`: 1

### Server Configuration
- **Port**: 5000
- **Workers**: 2 (Gunicorn)
- **Timeout**: 120 seconds

## Troubleshooting

### Common Issues

1. **Model not found error**
   - Ensure `DTI_MLP/model.pt` (or `model.pt.part*`) exists
   - Run `python train_mlp.py` to train the model (a few minutes on a CPU)

2. **Memory issues during training**
   - `train_mlp.py` keeps the 2831-value feature matrix of every pair in memory (about 0.4 GB); train on a subset of `BindingDB.csv` if needed
   - For `train_logkd.py`, reduce `--batch-size`

3. **RDKit installation issues**
   - Install via conda: `conda install -c conda-forge rdkit`

4. **NumPy version conflicts**
   - The project requires NumPy < 2.0.0 for compatibility

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## References

- [DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose): A Deep Learning Toolkit for Drug-Target Interaction Prediction (the earlier model and the baseline above)
- [RDKit](https://www.rdkit.org/): Morgan fingerprints
- [BindingDB](https://www.bindingdb.org/): A public database of measured binding affinities
- [TDC](https://tdcommons.ai/): Therapeutics Data Commons
