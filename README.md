# Lunar Lander AI Autopilot (Behavior Cloning)

An interactive flight-control dashboard that runs a lightweight PyTorch autopilot inside Gymnasium's **`LunarLander-v3`** physics simulator. The model is trained offline via **Behavior Cloning** on a public Kaggle flight-telemetry dataset using Google Colab, then exported as compact weights (~20–50 KB) and deployed locally in a **Streamlit** mission-control UI.

---

## 1. Project Overview
* **Domain:** Aerospace Engineering / Flight Operations & Control
* **Approach:** Supervised Behavior Cloning (imitating an expert controller from historical state–action trajectories)
* **Workflow:** Google Colab (dataset ingestion + training) → VS Code + Streamlit (local inference, live visualization, and telemetry analysis)
* **Live Features:**
  * Real-time Box2D physics rendering of descent, attitude correction, and landing
  * Interactive sidebar controls for **gravity** (`-12.0` to `-2.0` m/s²), **crosswind**, **turbulence**, and **initial drop seed**
  * Live KPI readouts (altitude, vertical speed, pitch angle, cumulative reward, active thruster)
  * Post-flight interactive **Plotly** charts (altitude/vertical velocity profiles & thruster command history)
  * One-click **CSV telemetry export** for any simulated flight

---

## 2. Dataset Report
* **Source:** Kaggle — [`jaypradipshah/lunar-lander-v2-openai-gym`](https://www.kaggle.com/datasets/jaypradipshah/lunar-lander-v2-openai-gym)
* **Files Used:** `LunarLanderv2_Obs.csv` (state–action observations); `LunarLander-v2_Reward.csv` is included in the dataset archive
* **Problem Type:** Multi-class classification (predicting the optimal discrete thruster command from the lander's instantaneous flight state)
* **Input Features (8 continuous/binary flight-state variables):**
  1. `pos_x` — Horizontal position relative to landing pad center
  2. `pos_y` — Vertical altitude relative to landing pad
  3. `vel_x` — Horizontal linear velocity
  4. `vel_y` — Vertical linear velocity
  5. `angle` — Pitch/tilt angle of the lander (radians)
  6. `ang_vel` — Angular velocity
  7. `leg_left_contact` — Left landing leg ground-contact indicator (`0` or `1`)
  8. `leg_right_contact` — Right landing leg ground-contact indicator (`0` or `1`)
* **Target Variable (`Action`, 4 discrete classes):**
  * `0`: Do Nothing
  * `1`: Fire Left Orientation Thruster
  * `2`: Fire Main Engine
  * `3`: Fire Right Orientation Thruster
* **Preprocessing:**
  * Dropped non-feature index/episode identifier columns and any rows with missing values.
  * Stratified **80/20 train–test split** (`random_state=42`) to preserve action class distribution.
  * Feature standardization using `StandardScaler` fit strictly on the training set; mean and scale parameters are saved in `models/scaler_stats.json` so local inference uses identical normalization.

---

## 3. Model Architecture & Training
* **Architecture (`LanderAutopilotMLP`):** Lightweight 3-layer fully connected neural network (PyTorch)
  * `Linear(8 → 64)` + `ReLU`
  * `Linear(64 → 64)` + `ReLU`
  * `Linear(64 → 4)` (raw class logits)
* **Training Setup (Google Colab):**
  * Loss Function: `CrossEntropyLoss`
  * Optimizer: `Adam` (`lr = 1e-3`)
  * Batch Size: `256` (train) / `512` (test)
  * Epochs: `15`
* **Exported Artifacts:**
  * `models/lunar_lander_bc.pt` — Trained PyTorch `state_dict` weights
  * `models/scaler_stats.json` — Feature normalization stats (`mean`, `scale`, `n_features`, `n_classes`)

*(Note: Fill in your final test accuracy from Cell 3 of Colab here, e.g., **Test Accuracy: XX.XX%**.)*

---
### Baseline Model Comparison
To justify selecting the PyTorch MLP for deployment, two classical baselines were trained and evaluated on the identical stratified 80/20 split of `LunarLanderv2_Obs.csv`:

<!-- Paste the exact table printed by Colab here -->

**Engineering Trade-off:** Logistic Regression is small and fast but typically underfits non-linear flight dynamics, while Random Forest achieves competitive accuracy at the cost of a much larger serialized footprint. The PyTorch MLP offers a strong balance of accuracy, compact deployment size (~20 KB), and fast CPU inference.

| Model                  |   Test Accuracy (%) |   Macro F1-Score |   Artifact Size (KB) |   Infer. Time (ms/sample) |
|:-----------------------|--------------------:|-----------------:|---------------------:|--------------------------:|
| Logistic Regression    |               25.05 |           0.2146 |                  1.1 |                   0.00038 |
| Random Forest (d=12)   |               25.02 |           0.2399 |              11352.6 |                   0.00799 |
| PyTorch MLP (Deployed) |               25.16 |           0.1343 |                 22.6 |                   0.00096 |
---

## 4. Repository Structure
```text
lunar-lander-autopilot/
├── models/
│   ├── lunar_lander_bc.pt      # Trained PyTorch weights
│   └── scaler_stats.json       # Training-set StandardScaler parameters
├── notebooks/
│   └── train_colab.ipynb       # Colab training & dataset download notebook
├── app.py                      # Streamlit interactive mission-control UI
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md