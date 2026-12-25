# Drug-Target Interaction Prediction

[![lint](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml)

A web application for predicting binding affinity (pKd) between drugs and protein targets: a small neural network on Morgan fingerprints and protein k-mer frequencies, trained on BindingDB_Kd.

**Live demo:** https://huggingface.co/spaces/congduytran12/ml-demos (Drug-target affinity tab; free shared hardware, so the first request may be slow).

## Overview

This project implements a Drug-Target Interaction (DTI) prediction system that predicts the binding affinity between drug molecules (SMILES notation) and protein targets (amino acid sequences). The deployed model is an MLP on a Morgan count fingerprint of the drug and amino-acid, dipeptide and conjoint-triad frequencies of the protein, trained on the BindingDB_Kd dataset and served by a Flask web application. It replaced the earlier DeepPurpose Transformer + CNN model, which was less accurate on the random split (see Evaluation).

## Features

- **Model**: MLP (2831 inputs, hidden 1024-512-128) on frozen features: Morgan count fingerprint (radius 2, 2048 bits) + protein k-mer frequencies. Weights and test metrics in `DTI_MLP/`
- **Light to serve**: needs only PyTorch, RDKit and NumPy at run time; a prediction takes milliseconds on a CPU
- **Applicability domain**: every prediction is labelled inside, at the edge of, or outside the region the model was trained on (similarity of the drug to the training drugs, protein seen or not), with the typical error measured for that group on held-out pairs (see Applicability domain)
- **Prediction interval**: an 80% interval around every predicted pKd, whose half-width was measured on held-out pairs with the same domain group and the same predicted level, with the measured coverage per group (see Prediction intervals)
- **Web Interface**: Flask web page with example inputs, units for Kd, the interval and the domain label next to the result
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

After every retraining run `python build_applicability.py`: it rewrites `DTI_MLP/applicability.npz` and `applicability.json`, which the web app uses to label predictions (see Applicability domain). `pytest` fails while these files belong to another model. The same holds for `DTI_MLP/uncertainty.json`, the half-widths of the prediction intervals, which `python dti_uncertainty.py export` rewrites (see Prediction intervals).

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
   - or click one of the three example buttons (carbonic anhydrase II with a drug that is inside, at the edge of, or outside the domain)
3. Click "Predict" to get the predicted pKd, the Kd with a readable unit, the 80% interval, the domain label with its explanation, the closest training drug and whether the protein was in the training data

![The web page after a prediction at the edge of the domain](docs/web-page.png)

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

**Response** for the example above (a pair with no real interaction: see Limitations):

```json
{"binding_affinity": 7.08, "kd_nM": 83.8,
 "applicability": {"domain": "outside", "drug_similarity": 0.37, "protein_in_training": false,
                   "nearest_training_drug": "CC(C)C[C@H](NC(=O)[C@@H](O)[C@H](N)Cc1ccccc1)C(=O)O",
                   "typical_error_pKd": 1.37, "message": "This exact protein sequence was not in the training data ..."},
 "interval": {"coverage": 0.8, "pKd_low": 5.30, "pKd_high": 8.85, "Kd_nM_low": 1.40, "Kd_nM_high": 5026,
              "half_width": 1.778, "based_on": "outside_protein|high", "n_calibration": 3542}}
```

`binding_affinity` is the predicted pKd (higher means tighter binding) and `kd_nM` the corresponding Kd in nM (`10 ** (9 - pKd)`). Earlier versions returned a 0-100 score under the same key. `applicability` says how close the pair is to the training data: `domain` is `inside`, `edge` or `outside`, `drug_similarity` the Tanimoto similarity (0 to 1) of the drug to its closest training drug (`nearest_training_drug`), `protein_in_training` whether this exact sequence was trained on, `typical_error_pKd` the RMSE of the model on held-out pairs in the same group (inside, edge, outside with a far drug, or outside with a new protein), and `message` a sentence for people. `interval` is the 80% interval of the predicted pKd (and the matching range of Kd, turned around because a higher Kd is a lower pKd): `half_width` is the pKd distance from the prediction to either end, `based_on` the group and prediction band whose held-out pairs it was measured on, and `n_calibration` how many pairs that was (see Prediction intervals); it is `null` when `DTI_MLP/uncertainty.json` is missing. Here the label is `outside` for two reasons: GFP was not in the training data and ibuprofen is unlike every training drug. Invalid input returns HTTP 400 with `{"error": "..."}`. The SMILES string must parse with RDKit, and the protein sequence must use only the 20 standard amino-acid letters.

**Batch prediction**: `POST /predict_batch` scores up to 200 pairs in one request. Send JSON,

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"pairs": [{"drug": "CC(=O)Oc1ccccc1C(=O)O", "target": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"}]}'
```

and the reply is `{"results": [{"drug": ..., "target": ..., "pKd": ..., "Kd_nM": ..., "error": null, "domain": "outside", "drug_similarity": 0.41, "protein_in_training": false, "typical_error_pKd": 1.37, "pKd_low": 4.49, "pKd_high": 8.05, "n_calibration": 3542}, ...]}`. Or send a CSV with the columns `drug` (or `smiles`) and `target` (or `protein`, `sequence`) and the header `Content-Type: text/csv` (`curl --data-binary @pairs.csv -H "Content-Type: text/csv" ...`) and the reply is a CSV with the columns `drug,target,pKd,Kd_nM,error,domain,drug_similarity,protein_in_training,typical_error_pKd,pKd_low,pKd_high,n_calibration` (everything after the first five was added later, so a reader that picks columns by position keeps working; `typical_error_pKd` is the same number as in the single prediction: the typical error of the model on held-out pairs with the same label; `pKd_low` and `pKd_high` are the ends of the 80% interval and `n_calibration` the number of held-out pairs it was measured on, as in the single prediction, and the three columns are left out when `uncertainty.json` is missing). A pair that fails validation gets its own `error`, no prediction and empty domain columns; the other pairs are still predicted. More than 200 pairs, or a request that is not in one of these two formats, returns HTTP 400. The combined [ml-demos Space](https://huggingface.co/spaces/congduytran12/ml-demos) has the same feature as a CSV upload.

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

## Applicability domain

The error of this model depends on how close a pair is to its training data, so every prediction carries a label (web page, `/predict_api`, `/predict_batch`). `applicability.py` computes it from two things: the Tanimoto similarity of the drug's Morgan fingerprint (radius 2, 2048 bits, the fingerprint the model itself uses, reduced to its set bits) to the most similar of the 7,312 training drugs, and whether this exact protein sequence is one of the 1,005 training proteins.

![RMSE of the deployed model on its held-out test pairs, by similarity of the drug to its closest training drug (left) and by label (right)](docs/applicability.png)

Measured on the 8,375 held-out test pairs of the deployed model. RMSE is in pKd units (1.0 = a 10x error in Kd). "Measured labels" leaves out the pairs censored at 10 uM (pKd 5, see Limitations); the interval is 95%, from resampling the pairs.

| Label | Rule | Test pairs | RMSE, measured labels | RMSE, all labels |
|---|---|---|---|---|
| inside | similarity 0.70 or more, protein in training | 7,830 (93.5%) | **0.80** (0.77-0.82) | 0.60 |
| edge | similarity 0.50 to 0.70 | 320 (3.8%) | **0.99** (0.88-1.10) | 1.00 |
| outside, far drug | similarity below 0.50 | 176 (2.1%) | **1.37** (1.21-1.52) | 1.37 |
| outside, new protein | protein sequence not in training, any drug | 49 (0.6%) | **1.37** (1.15-1.58) | 1.36 |

What this shows:
- The test RMSE of 0.65 in the Evaluation section is an average over mostly easy pairs: a random split leaves 93.5% of the test pairs inside the domain. For a drug unlike every training drug, or a protein the model has not seen, the typical error is about 1.4 pKd units, more than 20 times in Kd.
- The error rises as the similarity falls below about 0.7 (left panel; the bins below 0.5 hold only 39 to 76 pairs each, so their order is not reliable). The thresholds 0.70 and 0.50 are round numbers read from that curve. The same ordering holds on the validation split (0.80, 1.08, 1.69 and 1.41 for the four rows), so it is not an accident of the test set.
- "All labels" looks better for the inside group only because half of its pairs (50%) are censored at pKd 5, against 1% to 4% in the other groups; compare the groups on measured labels.

Caveats:
- The label describes the data around a pair, not the correctness of the prediction. A drug far from the training drugs can still be predicted well, an inside pair can be wrong, and the label says nothing about whether the drug binds (see Limitations).
- The protein is matched by its exact sequence (letters outside the 20 standard ones are ignored). A mutant, an isoform or another species' version of a trained protein therefore counts as new, which errs on the safe side. The new-protein row rests on 49 test pairs, so its error is a rough estimate.
- The numbers come from one model and one split (seed 1) of BindingDB Kd values; they do not transfer to other data.
- The run-time part needs only NumPy and RDKit and takes about 0.5 ms per pair.

To rebuild after retraining (needs `BindingDB.csv` and the training requirements, about 15 s on a CPU):

```bash
python build_applicability.py --plot docs/applicability.png
```

The script first rebuilds the exact train/validation/test split of `train_mlp.py` and stops, writing nothing, unless the model's RMSE on the rebuilt test pairs equals the one in `DTI_MLP/metrics.json`; this proves the "training drugs" are the ones the model saw. It then writes `DTI_MLP/applicability.npz` (fingerprints and SMILES of the training drugs, hashes of the training proteins) and `DTI_MLP/applicability.json` (thresholds, the table above, the SHA-256 of the model file), and stops if the error no longer rises by at least 10% from inside to edge and from edge to a far drug (and is not at least 10% higher for a new protein than inside), on both the test and the validation split. `pytest` fails while the files belong to another model or to another split of the committed data.

## Prediction intervals

Every prediction also carries an 80% interval (web page, `/predict_api`, `/predict_batch`), for example "pKd 6.93, 80% interval pKd 5.3 to 8.5 (Kd 2.89 nM to 4.69 uM)". `uncertainty.py` measures it instead of assuming a distribution, with split conformal prediction: on a set of held-out pairs, the half-width is the ceil((n + 1) * 0.8)-th smallest value of |recorded pKd - predicted pKd|, so about 80% of pairs like those have an error no larger than that. A drug-target pair can be a held-out pair of two kinds of split (see below) and is then predicted twice, by networks with different training sets: both predictions are in the quantile, but every count below (and `n_calibration`) counts the pair once, and the evaluations keep a pair on one side of the split between calibration and measurement. The error of this model differs a lot from pair to pair, so a half-width is measured for every *cell*, a combination of a calibration group and a prediction band, from the held-out pairs of that cell only (a "Mondrian" conformal predictor):

- **Calibration group**: the labels of the Applicability domain, with `inside` split in two. A drug whose fingerprint is that of a training drug was seen in training, with other proteins; a merely similar drug (Tanimoto 0.70 to below 1) was not. Their errors are far apart (table below): with one half-width for every pair, the first kind is covered too often (0.918) and the second too rarely (0.768).
- **Prediction band**: predicted pKd below 5.5, or 5.5 and above. 47% of the recorded labels sit exactly at the cutoff pKd 5 (see Limitations), and they are concentrated among the low predictions: 70% of the 12,315 held-out predictions below 5.5 have the recorded value at the cutoff, against 24% of the other 12,802. The low band gets a much narrower interval (half-widths 0.26 to 0.89 against 1.11 to 1.78).

A cell with fewer than 30 held-out pairs has no half-width of its own: the app takes the one of its group, and for a group with fewer than 30 the one of all pairs, and `based_on` and `n_calibration` then name that group (or `all`) and its count (no such cell exists in the served file). The half-widths served by the app (`DTI_MLP/uncertainty.json`; pKd units, the full width of the interval is twice that):

| Calibration group | Held-out pairs | Half-width | Predicted below 5.5 | Predicted 5.5 or more |
|---|---|---|---|---|
| inside, drug identical to a training drug | 7,338 | 0.66 | 0.26 (4,603 pairs) | 1.11 (2,741) |
| inside, similar drug | 3,451 | 1.31 | 0.89 (1,073) | 1.57 (2,393) |
| edge | 1,531 | 1.43 | 0.86 (610) | 1.60 (931) |
| outside, far drug | 4,531 | 1.30 | 0.45 (1,646) | 1.50 (2,891) |
| outside, new protein | 7,831 | 1.41 | 0.65 (4,294) | 1.78 (3,542) |

### Where the held-out pairs come from

The deployed network's own 8,375 test pairs hold only 176 pairs with a far drug and 49 with a new protein, too few to measure those groups. `dti_uncertainty.py` therefore trains 5 networks with the recipe of `train_mlp.py` (same features, loss, optimiser and early stopping) on each of three splits of `BindingDB.csv`, and pools the held-out pairs of all 15: the random 70/10/20 split with seed 1 (the split of the deployed model), a cold-drug split and a cold-target split (no test drug, or protein, is in training or validation). The first network of the random split has the recipe, the split and the seed of the deployed model, but it is a replica and not the served weights (test RMSE 0.655 against 0.652; the five networks of that split have 0.651 to 0.655). The half-widths are measured on the first network of each split; the other four are used only for the ensemble comparison below. The 15 networks took 23 minutes on 2 CPU cores (about 3 minutes for a network of the random split; the cold splits stop after 9 or 10 epochs).

| Split | Held-out pairs | inside, identical drug | inside, similar drug | edge | outside, far drug | outside, new protein | at the cutoff pKd 5 |
|---|---|---|---|---|---|---|---|
| random | 8,375 | 6,823 | 1,007 | 320 | 176 | 49 | 47.1% |
| cold drug | 8,978 | 631 | 2,633 | 1,273 | 4,392 | 49 | 46.6% |
| cold target | 7,764 | 0 | 0 | 0 | 0 | 7,764 | 46.2% |
| all, rows | 25,117 | 7,454 | 3,640 | 1,593 | 4,568 | 7,862 | |
| all, distinct pairs | 20,461 | 7,338 | 3,451 | 1,531 | 4,531 | 7,831 | |

The groups are measured against the training part of each split, as the app does for a new pair. The three splits hold 25,117 held-out predictions of 20,461 distinct pairs: 4,339 pairs are held out in two kinds of split (4,022) or in all three (317) and are predicted once for each, by networks that did not train on the same pairs, so the same pair can fall in two groups (the groups add up to 24,682 pairs, more than 20,461). The half-widths are quantiles of all 25,117 rows; the counts in the first table count each pair once in each group it falls in.

### How well does it hold?

Calibration on a random half of the pooled pairs, measurement on the other half (a pair is on one side only, with all its rows), repeated for 40 random halvings (the mean is shown). The target is 0.80 everywhere. The last column is the mean full width of the interval in pKd units.

| Recipe (one network) | all | inside, identical | inside, similar | edge | far drug | new protein | predicted < 5.5 | predicted >= 5.5 | width |
|---|---|---|---|---|---|---|---|---|---|
| one half-width for every pair | 0.801 | 0.918 | 0.768 | 0.720 | 0.761 | 0.743 | 0.923 | 0.682 | 2.35 |
| one per group | 0.800 | 0.800 | 0.798 | 0.802 | 0.798 | 0.801 | 0.918 | 0.686 | 2.30 |
| **one per group and band (served)** | 0.801 | 0.801 | 0.799 | 0.801 | 0.800 | 0.801 | 0.800 | 0.801 | **2.04** |

By kind of split and by kind of label, for the served recipe on the same halves: 0.825 on random-split pairs, 0.776 on cold-drug pairs and 0.803 on cold-target pairs; 0.898 for the pairs whose recorded value is the cutoff and **0.715 for the pairs with a real measurement**. The intervals are about what BindingDB records for a pair, and the cutoff pairs, which the model predicts well, make up for part of the misses on the measured ones.

Three further checks, all in `results_uncertainty/analysis.txt` and recorded in `uncertainty.json`:

- **On the deployed network itself.** The numbers above come from networks retrained with the recipe, not from the weights in `DTI_MLP/`. `python dti_uncertainty.py export --check-deployed` also predicts the 8,375 test pairs with the served weights (it stops unless their RMSE is the 0.652 of `metrics.json`) and counts how many fall inside the served intervals: **82.6% overall** (inside with an identical drug 82.1% of 6,823 pairs, inside with a similar drug 92.1% of 1,007, edge 83.1% of 320), but **only 52.3% of the 176 far-drug pairs** and 69.4% of the 49 new-protein pairs, and 74.5% of the 4,432 pairs with a real measurement. These pairs are part of what the half-widths were measured on, so this checks that the numbers fit the served network and is not an independent test. The far-drug group's 4,568 held-out predictions are 96% from the cold-drug split (4,392), 66% of which have the recorded value at the cutoff and are predicted well, while only 1 of the 176 far-drug pairs of the random split has (0.6%). The half-width of that cell is therefore set mostly by easy pairs, and it is too small for far-drug pairs with a real measurement.
- **A kind of pair that is not in the calibration.** Calibrating on two kinds of split and measuring on the third (without the pairs that are also held out in the third: their recorded labels would be shared) covers 0.947 of the random-split pairs (too wide: the cold splits have larger errors), 0.778 of the cold-drug pairs (inside the domain only 0.56 to 0.59, because these cells then come from the random split alone) and 0.878 of the cold-target pairs. Calibrating on the random split alone, which is all the deployed network's own test pairs can give, covers 0.779 of the cold-drug pairs and 0.878 of the cold-target pairs. The coverage therefore holds for pairs like the ones the half-widths were measured on: for a kind of split that was left out it ranged from 0.78 to 0.95, and for the 176 far-drug pairs of the random split it was 0.51.
- **An ensemble.** The five networks of a split, averaged, have a lower RMSE than one network: 0.635 against 0.653 (random), 1.052 against 1.073 (cold drug) and 1.172 against 1.189 (cold target). Intervals around the mean are 4% narrower (1.96 against 2.04) at the same coverage. The spread of the five predictions says something about the error (Spearman correlation with the absolute error 0.58 random, 0.29 cold drug, 0.33 cold target), but intervals scaled by it are not better than one half-width per cell: they cover 0.874 of the pairs predicted below 5.5 and 0.736 of the others, at width 2.11. The app serves one network: an ensemble would be about 70 MB instead of 14 MB, for an RMSE lower by 0.017 to 0.021 pKd units and 4% narrower intervals.

What the numbers do not say: the interval is not a guarantee for one pair but an average over the three kinds of held-out pairs and over the recorded labels (47% of them the cutoff); it assumes the pair is like the held-out pairs; and it says nothing about whether the drug binds the protein (see Limitations).

To rebuild after retraining (the first command repeats the 23-minute experiment and is resumable; the others take seconds):

```bash
python dti_uncertainty.py train --seeds 1 --members 5     # 15 networks, saves results_uncertainty/preds_*.npz
python dti_uncertainty.py analyze > results_uncertainty/analysis.txt
python dti_uncertainty.py export --check-deployed         # writes DTI_MLP/uncertainty.json
```

`train` needs PyTorch and `BindingDB.csv`. Every file it writes records the data, recipe, network and split it was made with (a hash), the ids of its pairs and the number of networks it was started for, and a network is added to a file only when all of that is the same as now: after a change of data or recipe `train` stops without touching the files (use another `--out` folder). `analyze` and `export` need only the saved predictions (committed, 0.6 MB); the committed ones were made before the ids and the record were saved, so for them the pair ids are rebuilt from `BindingDB.csv` (whose labels must equal the labels of the held-out pairs, which checks the data and the split but not the recipe; `uncertainty.json` then has `setup_sha256: null`). `export` stops when a run has fewer networks than it was started for, when a kind of split is missing, or when the files were made with different data or recipes, and it writes only intervals the app can serve (one network, finite half-widths). For the check on the deployed network, PyTorch and `BindingDB.csv` are needed. `uncertainty.json` stores the SHA-256 of the model file, and the app and `pytest` refuse a file that belongs to another model. The runtime part (`uncertainty.py`) needs only NumPy.

## Limitations

- The deployed model was trained on a random 70/10/20 split of drug-target pairs (test RMSE 0.65 pKd, Pearson 0.87). For drugs or proteins that are not in BindingDB the error is larger (about 1.0 to 1.2 pKd in the cold splits above), and there the model does not beat a per-protein or per-drug average. Treat predictions for new molecules as a rough ranking. The web page and the API say when a pair is outside the region the model was trained on (see Applicability domain).
- The model sees the drug and the protein through separate features and has no interaction layer, so a large part of its accuracy comes from knowing how strongly each drug and each protein binds on average. A pair that does not interact at all can still get a high score: the README example (ibuprofen and GFP) is predicted at pKd 7.08, and a few random proteins get pKd above 7 for ibuprofen even though the mean over 40 random proteins is 5.5. Do not read a single prediction as evidence that a drug binds a protein.
- 47% of the BindingDB Kd values are censored at 10 uM (pKd 5), which pulls predictions toward that value. Treating them differently in the loss (see above) did not remove the effect, and the deployed model uses plain `mse`.
- The 80% interval holds for 80% of the pooled held-out pairs and for 72% of those whose recorded value is a real measurement; on the deployed network's own 176 far-drug test pairs it held for only 52%, and for a kind of pair that was left out of the calibration it ranged from 0.78 to 0.95 (see Prediction intervals).

## Project Structure

```
Drug-Target-Interaction-Prediction/
├── app.py                  # Flask web application
├── applicability.py       # Labels a prediction inside / edge / outside the training data (needs only NumPy and RDKit)
├── batch.py               # Reads and writes the CSV files of batch prediction (also used by the Hugging Face demo)
├── uncertainty.py         # Conformal half-widths of the 80% interval, reading DTI_MLP/uncertainty.json and writing files atomically (needs only NumPy)
├── tests/                 # pytest: batch logic, web page and API (the model is replaced by a stand-in), applicability labels, prediction intervals, Dockerfile contents
├── dti_mlp.py             # Features, network and Predictor shared by app.py and the training scripts
├── train_mlp.py           # Trains the deployed model (writes DTI_MLP/)
├── build_applicability.py # Measures the error by label on the held-out pairs and writes DTI_MLP/applicability.*; run after training
├── dti_uncertainty.py     # Trains the 15 networks, measures the coverage of the intervals and writes DTI_MLP/uncertainty.json
├── prepare_data.py        # Downloads BindingDB_Kd from TDC and writes BindingDB.csv
├── train_logkd.py         # Training script for the earlier DeepPurpose pKd model
├── dti_improve.py         # Feature, censored-label and multi-seed experiments (frozen features + MLP)
├── requirements.txt       # Run-time dependencies (web app)
├── requirements-train.txt # Extra dependencies for training and experiments
├── Dockerfile            # Docker configuration
├── BindingDB.csv         # Dataset snapshot (written by prepare_data.py, read by the training and evaluation scripts)
├── DTI_MLP/              # Deployed model (loaded by app.py)
│   ├── model.pt.part00-03   # model.pt split into 4 parts
│   ├── metrics.json
│   ├── applicability.npz    # training-drug fingerprints and SMILES, training-protein hashes
│   ├── applicability.json   # thresholds, error per label, SHA-256 of the model file
│   └── uncertainty.json     # half-widths of the 80% interval per group and band, measured coverage, SHA-256 of the model file
├── results_uncertainty/  # Predictions of the 15 networks on their held-out pairs (preds_*.npz) and the printout of the analysis
├── docs/                 # Images of this README (page screenshot, applicability figure)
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
