# Transformer Encoder Scratch Build & Visualization Dashboard

This project implements a Transformer Encoder from scratch using PyTorch and visualizes its internal self-attention mechanics using an interactive Streamlit application. 

It covers scaled dot-product attention, multi-head attention, positional encodings, learning rate warmup, gradient clipping, and model explainability techniques.

---

## Directory Structure

```text
transformer_project/
├── app/
│   └── app.py                # Streamlit visualization application
├── model/
│   └── model.py              # Manual implementation of the Transformer Encoder
├── training/
│   └── train.py              # Model training script with telemetry logging
├── verification/
│   ├── run_verification.py   # Codebase verification script
│   ├── attention_output.json # Attention verification results
│   └── encodings_output.json # Encodings verification results
├── reports/
│   └── attention_head_biography.md # Report analyzing 3 attention heads
├── logs/
│   └── training_metrics.csv  # Logged attention entropy metrics over epochs
├── snapshots/
│   ├── epoch_1_weights.pt    # Attention weights snapshot from Epoch 1
│   └── final_epoch_weights.pt # Attention weights snapshot from Final Epoch
├── Dockerfile                # Docker container build script
├── docker-compose.yml        # Docker Compose configuration file
├── requirements.txt          # Python dependencies list
└── README.md                 # Project documentation and guide
```

---

## Installation & Local Setup

### Prerequisites
- Python 3.10 or higher
- Docker & Docker Compose (optional, for containerization)

### Local installation
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the codebase verification script to confirm shapes match specifications:
   ```bash
   python -m verification.run_verification
   ```

3. Train the model on the sentiment dataset:
   ```bash
   python -m training.train
   ```

4. Run the Streamlit application locally:
   ```bash
   streamlit run app/app.py
   ```

---

## Running with Docker Compose

To build and run the entire application containerized (which includes mounting local files and mapping the port):

1. Launch Docker Compose:
   ```bash
   docker-compose up --build -d
   ```

2. Check the container status and health:
   ```bash
   docker-compose ps
   ```

3. Access the Streamlit dashboard in your web browser:
   [http://localhost:8501](http://localhost:8501)

---

## Key Dashboard Features

1. **Self-Attention Heatmap**: Interactive heatmap mapping relationships between each pair of tokens in a sequence. Users can select layers and individual heads to inspect how representations change.
2. **Token Attribution (Saliency)**: Highlights words in the input sentence based on their contribution to the `[CLS]` token across all layers and heads.
3. **Entropy Tracking**: Renders dynamic learning curves showing how the entropy of attention distributions changes across training epochs. A low entropy indicates that a head has focused on a small, specific subset of tokens.
