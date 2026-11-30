# eeg-lstm-mental-state
Multi-channel EEG brainwave mental state classification using PyTorch LSTM with strict leak-free preprocessing.

# Leak-Free Multi-Channel EEG Mental State Classification using LSTM

This repository implements a leak-free Long Short-Term Memory (LSTM) network to classify human cognitive mental states from multi-channel electroencephalogram (EEG) time-series data.

---

## 1. Introduction

Recurrent Neural Networks (RNNs) and LSTMs excel at processing sequential data where temporal order governs pattern representation. While standard time-series benchmarks frequently rely on financial stock prediction—a domain heavily prone to random walks and temporal lag—this project targets non-stationary biomedical signals. 

By employing a multi-channel EEG mental state classification architecture, this project demonstrates how LSTMs learn temporal oscillatory dependencies across continuous frequencies while strictly eliminating synthetic data leakage during data generation and feature scaling.

---

## 2. Case Description

* **Task Type:** Sequence-to-Label (Many-to-One) Multi-Class Classification.
* **Target Classes:** `0: Neutral`, `1: Concentrating`, `2: Relaxed`.
* **Physiological Basis:** Human mental states manifest in distinct brainwave frequency bands:
  * **Neutral (Alpha wave):** ~10 Hz
  * **Concentrating (Beta wave):** ~20 Hz with high-frequency variance
  * **Relaxed (Theta wave):** ~5 Hz with higher amplitude
* **Leakage Prevention Design:** Rather than allowing the network to memorize absolute timestamp coordinates t, each generated sequence injects independent random phase shifts (phi ~ U(0, 2pi)) and frequency jitter.

---

## 3. Data Description

* **Format:** 3D Tensor of shape `(Batch_Size, Sequence_Length, Num_Channels)`
* **Sequence Length (T):** 60 timesteps per sample window (1-second window at 60 Hz sampling rate).
* **Channels (C):** 4 physiological sensor channels (`TP9`, `AF7`, `AF8`, `TP10`).
* **Sample Count (N):** 1,200 total sequence samples (80% Train, 20% Test split).
* **Data Preprocessing Pipeline:**
  1. Train-test splitting (`train_test_split`, `test_size=0.2`) executed **before** feature scaling.
  2. 2D Reshaping to `(N * T, C)` for feature standardization.
  3. `StandardScaler` fitted **exclusively on the training split**, then applied to transform both training and testing sets.

---

## 4. Performance Analysis

### Evaluation Setup
The model is trained using Cross-Entropy Loss and the Adam optimizer (lr = 0.001) over 20 epochs with a batch size of 32.

### Visualizations

#### Multi-Channel EEG Signals Across Mental States
![EEG Signals](eeg_Waves.png)

#### Confusion Matrix Evaluasi LSTM
![Confusion Matrix](CM_LSTMRNN.png)

### Metrics & Expected Output
Due to distinct spectral signatures across classes and strict preprocessing isolation:
* **Train / Test Isolation:** Prevents artificially inflated evaluation scores caused by data leakage.
* **Model Convergence:** Loss decreases smoothly as the LSTM hidden state h_t successfully captures underlying spectral oscillations across channels.
* **Classification Report Output:** Evaluated via Precision, Recall, and F1-Score on unseen test batches (`Neutral`, `Concentrating`, `Relaxed`).

---

## 5. Coding

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# 1. Setup Random Seeds & Computing Device
np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Synthetic EEG Time-Series Generation (Leak-Free Setup)
num_samples, seq_length, num_channels, num_classes = 1200, 60, 4, 3
X_list, y_list = [], []

for _ in range(num_samples):
    label = np.random.choice(num_classes)
    phase = np.random.uniform(0, 2 * np.pi)
    freq_var = np.random.uniform(0.9, 1.1)
    t = np.linspace(0, 2 * np.pi * freq_var, seq_length) + phase
    
    channels = []
    for _ in range(num_channels):
        noise = np.random.normal(0, 0.2, seq_length)
        if label == 0:
            sig = np.sin(10 * t) + noise
        elif label == 1:
            sig = np.sin(20 * t) + 0.5 * np.random.normal(size=seq_length) + noise
        else:
            sig = 1.5 * np.sin(5 * t) + noise
        channels.append(sig)
        
    X_list.append(np.array(channels).T)
    y_list.append(label)

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int64)

# 3. Strict Dataset Splitting & Preprocessing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
N_tr, T, C = X_train.shape
N_te, _, _ = X_test.shape

X_train_scaled = scaler.fit_transform(X_train.reshape(-1, C)).reshape(N_tr, T, C)
X_test_scaled  = scaler.transform(X_test.reshape(-1, C)).reshape(N_te, T, C)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train)),
    batch_size=32, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(torch.tensor(X_test_scaled), torch.tensor(y_test)),
    batch_size=32, shuffle=False
)

# 4. LSTM Architecture Definition
class EEGLSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1])

model = EEGLSTMClassifier(num_channels, 64, 2, num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Model Training
model.train()
for epoch in range(20):
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()

# 6. Model Evaluation
model.eval()
all_preds, all_targets = [], []
with torch.no_grad():
    for X_b, y_b in test_loader:
        preds = model(X_b.to(device)).argmax(dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(y_b)

print(classification_report(
    torch.cat(all_targets).numpy(), 
    torch.cat(all_preds).numpy(), 
    target_names=["Neutral", "Concentrating", "Relaxed"]
))
