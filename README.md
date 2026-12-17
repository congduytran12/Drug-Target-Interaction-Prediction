# Drug-Target Interaction Prediction

A deep learning-based web application for predicting binding affinity between drugs and protein targets using the DeepPurpose framework.

## Overview

This project implements a Drug-Target Interaction (DTI) prediction system that uses transformer-based drug encoding and CNN-based target encoding to predict the binding affinity between drug molecules (SMILES notation) and protein targets (amino acid sequences). The model is trained on the BindingDB_Kd dataset and deployed as a Flask web application.

## Features

- **Deep Learning Model**: Combines Transformer encoder for drugs and CNN encoder for protein targets
- **Trained Model**: DeepPurpose Transformer + CNN architecture, trained from scratch on BindingDB_Kd (weights in `DTI_Model/`)
- **Web Interface**: User-friendly Flask-based web application
- **REST API**: JSON-based API endpoint for programmatic access
- **Docker Support**: Containerized deployment with health checks
- **Normalized Output**: Binding affinity predictions normalized to 0-100 scale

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

To train the model from scratch:

```bash
python train.py
```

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
4. Normalizes target values to 0-100 range using MinMaxScaler
5. Trains the model and saves it to `DTI_Model/` directory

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

**Response:** `{"binding_affinity": 1.69}`. Invalid input returns HTTP 400 with `{"error": "..."}`. The SMILES string must parse with RDKit, and the protein sequence must use only the 20 standard amino-acid letters.

## Limitations

- The score is a linear min-max rescaling (0-100) of raw Kd values, not a log transform, so most predictions sit near the low end. Treat it as a relative ranking, not a Kd in nM.
- No test-set metrics are reported yet. `train.py` splits drug-target pairs at random, which is optimistic for drugs or proteins the model has not seen.

## Project Structure

```
Drug-Target-Interaction-Prediction/
├── app.py                  # Flask web application
├── train.py               # Model training script
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── BindingDB.csv         # Dataset snapshot (written by train.py, read by the Colab notebook)
├── DTI_Model/            # Trained model files
│   └── model.pt
├── data/                 # TDC download cache (created by train.py, not committed)
├── notebooks/            # Colab notebook: log-Kd and cold-split evaluation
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
   - Predicts binding affinity score (0-100 scale)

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
