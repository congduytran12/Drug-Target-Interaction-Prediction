# Drug-Target Interaction Prediction

[![lint](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Drug-Target-Interaction-Prediction/actions/workflows/lint.yml)

A deep learning-based web application for predicting binding affinity between drugs and protein targets using the DeepPurpose framework.

## Overview

This project implements a Drug-Target Interaction (DTI) prediction system that uses transformer-based drug encoding and CNN-based target encoding to predict the binding affinity between drug molecules (SMILES notation) and protein targets (amino acid sequences). The model is trained on the BindingDB_Kd dataset and deployed as a Flask web application.

## Features

- **Deep Learning Model**: Combines Transformer encoder for drugs and CNN encoder for protein targets
- **Trained Model**: DeepPurpose Transformer + CNN architecture, trained from scratch on BindingDB_Kd (weights in `DTI_Model/`)
- **Web Interface**: User-friendly Flask-based web application
- **REST API**: JSON-based API endpoint for programmatic access
- **Docker Support**: Containerized deployment with health checks
- **pKd Output**: Predicts pKd = 9 - log10(Kd in nM) (higher means tighter binding) and the matching Kd in nM

## Technology Stack

- **Backend**: Flask 
- **Deep Learning**: PyTorch, DeepPurpose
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
   - The trained model should be in the `DTI_Model/` directory
   - If not available, you'll need to train the model first (see Training section)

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
Click on http://localhost:5000 after running the below command to open the application.

## Training the Model

The deployed model in `DTI_Model/` was trained with `train_logkd.py` (target: pKd; needs `BindingDB.csv` and an NVIDIA GPU):

```bash
python train_logkd.py            # saves to DTI_Model_logkd/ and writes metrics.json; copy model.pt and config.pkl into DTI_Model/ to deploy
```

`train.py` is the original script: it downloads BindingDB_Kd from TDC, min-max scales raw Kd to 0-100 and reports no test metrics. Its output is **not** compatible with the current `app.py`. The settings below are shared by both scripts.

### Training Configuration

- **Drug Encoding**: Transformer
- **Target Encoding**: CNN
- **Hidden Dimensions**: [1024, 1024, 512]
- **Training Epochs**: 30
- **Learning Rate**: 0.0001
- **Batch Size**: 128
- **CNN Filters**: [32, 64, 96]
- **CNN Kernels**: [4, 8, 12]
- **Data Split**: random split of drug-target pairs, 70% train, 10% validation, 20% test (seed 1)

The training process:
1. Downloads BindingDB_Kd dataset from TDC (Therapeutics Data Commons)
2. Harmonizes affinity values using max_affinity mode
3. Filters data (Y values between 0.001 and 1,000,000)
4. `train.py`: normalizes target values to 0-100 with MinMaxScaler; `train_logkd.py`: converts Kd to pKd instead
5. Trains the model and saves it to a model directory (`DTI_Model/` for `train.py`, `DTI_Model_logkd/` for `train_logkd.py`)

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

**Response:** `{"binding_affinity": 5.36, "kd_nM": 4414.4}`, where `binding_affinity` is the predicted pKd (higher means tighter binding) and `kd_nM` the corresponding Kd in nM (`10 ** (9 - pKd)`). Earlier versions returned a 0-100 score under the same key. Invalid input returns HTTP 400 with `{"error": "..."}`. The SMILES string must parse with RDKit, and the protein sequence must use only the 20 standard amino-acid letters.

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

## Limitations

- The deployed model was trained on a random 70/10/20 split of drug-target pairs (test RMSE 0.81 pKd, Pearson 0.79). For drugs or proteins that are not in BindingDB the error is larger (about 1.2 pKd in the cold splits above), and there the model does not beat a per-protein or per-drug average. Treat predictions for new molecules as a rough ranking.
- Many BindingDB Kd values are censored at 10 uM (pKd 5), which pulls predictions toward that value.

## Project Structure

```
Drug-Target-Interaction-Prediction/
├── app.py                  # Flask web application
├── train.py               # Original training script (0-100 score, not used by app.py)
├── train_logkd.py         # Training script for the deployed pKd model
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── BindingDB.csv         # Dataset snapshot (written by train.py, read by the Colab notebook)
├── DTI_Model/            # Trained model files
│   └── model.pt
├── data/                 # TDC download cache (created by train.py, not committed)
├── notebooks/            # log-Kd and cold-split evaluation (Colab notebook + local GPU script)
├── static/               # Static web assets
│   └── css/
│       └── style.css
└── templates/            # HTML templates
    └── index.html
```

## Model Architecture

The DTI prediction model uses a hybrid architecture:

1. **Drug Encoder (Transformer)**:
   - Processes SMILES strings using transformer architecture
   - Hidden dimension: 128
   - MPNN depth: 3

2. **Target Encoder (CNN)**:
   - Processes protein sequences using convolutional layers
   - Filters: [32, 64, 96]
   - Kernel sizes: [4, 8, 12]

3. **Classification Head**:
   - Fully connected layers: [1024, 1024, 512]
   - Predicts pKd (9 - log10 of Kd in nM)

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
   - Ensure `DTI_Model/model.pt` exists
   - Run `python train.py` to train the model

2. **Memory issues during training**
   - Reduce batch size in `train.py`
   - Reduce model hidden dimensions

3. **RDKit installation issues**
   - Install via conda: `conda install -c conda-forge rdkit`

4. **NumPy version conflicts**
   - The project requires NumPy < 2.0.0 for compatibility

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## References

- [DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose): A Deep Learning Toolkit for Drug-Target Interaction Prediction
- [BindingDB](https://www.bindingdb.org/): A public database of measured binding affinities
- [TDC](https://tdcommons.ai/): Therapeutics Data Commons
