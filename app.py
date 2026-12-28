import json
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import gymnasium as gym
from pathlib import Path

st.set_page_config(page_title="Lunar Lander AI Autopilot", layout="wide")

MODEL_PATH = Path("models/lunar_lander_bc.pt")
SCALER_PATH = Path("models/scaler_stats.json")

ACTION_LABELS = {
    0: "Do Nothing",
    1: "Left Thruster",
    2: "Main Engine",
    3: "Right Thruster",
}


class LanderAutopilotMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load_model_and_scaler():
    with open(SCALER_PATH, "r") as f:
        stats = json.load(f)
    model = LanderAutopilotMLP(stats["n_features"], stats["n_classes"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, stats


def predict_action(model, stats, obs):
    mean = np.array(stats["mean"], dtype=np.float32)
    scale = np.array(stats["scale"], dtype=np.float32)
    x = (np.array(obs, dtype=np.float32) - mean) / np.where(scale == 0, 1.0, scale)
    with torch.no_grad():
        logits = model(torch.tensor(x).unsqueeze(0))
        return int(logits.argmax(dim=1).item())


st.title("Lunar Lander AI Autopilot (Behavior Cloning)")
st.caption("Trained on the Kaggle `lunar-lander-v2-openai-gym` dataset in Colab · Running locally in `LunarLander-v3`")

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error("Missing `models/lunar_lander_bc.pt` or `models/scaler_stats.json`. Download them from Colab and place them in the `models/` folder.")
    st.stop()

model, stats = load_model_and_scaler()

# Sidebar Flight Controls
st.sidebar.header("Flight Environment Controls")
gravity = st.sidebar.slider("Gravity (m/s²)", min_value=-12.0, max_value=-2.0, value=-10.0, step=0.5)
enable_wind = st.sidebar.checkbox("Enable Crosswind", value=False)
wind_power = st.sidebar.slider("Wind Power", min_value=0.0, max_value=20.0, value=8.0, step=1.0, disabled=not enable_wind)
turbulence_power = st.sidebar.slider("Turbulence Power", min_value=0.0, max_value=2.0, value=1.0, step=0.1, disabled=not enable_wind)
seed = st.sidebar.number_input("Initial Drop Seed", min_value=0, max_value=9999, value=42, step=1)
max_steps = st.sidebar.slider("Max Simulation Steps", min_value=100, max_value=1000, value=500, step=50)
run_btn = st.sidebar.button("Run Autopilot Simulation", type="primary", use_container_width=True)

col_sim, col_kpi = st.columns([2, 1])

with col_sim:
    frame_slot = st.empty()
    status_slot = st.empty()

with col_kpi:
    st.subheader("Live Telemetry")
    kpi_alt = st.empty()
    kpi_vy = st.empty()
    kpi_angle = st.empty()
    kpi_reward = st.empty()
    kpi_action = st.empty()

if run_btn:
    env = gym.make(
        "LunarLander-v3",
        continuous=False,
        gravity=float(gravity),
        enable_wind=enable_wind,
        wind_power=float(wind_power),
        turbulence_power=float(turbulence_power),
        render_mode="rgb_array",
    )
    obs, _ = env.reset(seed=int(seed))
    total_reward = 0.0
    history = []

    for step in range(max_steps):
        action = predict_action(model, stats, obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)

        history.append({
            "step": step,
            "pos_x": float(obs[0]),
            "pos_y": float(obs[1]),
            "vel_x": float(obs[2]),
            "vel_y": float(obs[3]),
            "angle_deg": float(math.degrees(obs[4])),
            "action": action,
            "action_label": ACTION_LABELS.get(action, str(action)),
            "reward": float(reward),
            "cumulative_reward": total_reward,
        })

        # Update UI every 2 steps for smooth rendering
        if step % 2 == 0 or terminated or truncated:
            frame = env.render()
            frame_slot.image(frame, caption=f"Step {step} · {ACTION_LABELS.get(action, action)}", use_container_width=True)
            kpi_alt.metric("Altitude (pos_y)", f"{obs[1]:.3f}")
            kpi_vy.metric("Vertical Speed (vel_y)", f"{obs[3]:.3f}")
            kpi_angle.metric("Pitch Angle (deg)", f"{math.degrees(obs[4]):.1f}°")
            kpi_reward.metric("Cumulative Reward", f"{total_reward:.1f}")
            kpi_action.metric("Active Thruster", ACTION_LABELS.get(action, str(action)))

        if terminated or truncated:
            break

    env.close()

    if total_reward >= 200:
        status_slot.success(f"SAFE LANDING · Final Reward: {total_reward:.1f} ({len(history)} steps)")
    elif terminated and obs[1] <= 0.05:
        status_slot.error(f"HARD LANDING / CRASH · Final Reward: {total_reward:.1f} ({len(history)} steps)")
    else:
        status_slot.warning(f"FLIGHT ENDED · Final Reward: {total_reward:.1f} ({len(history)} steps)")

    df_log = pd.DataFrame(history)

    st.divider()
    st.subheader("Post-Flight Telemetry Analysis")
    c1, c2 = st.columns(2)

    with c1:
        fig_alt = go.Figure()
        fig_alt.add_trace(go.Scatter(x=df_log["step"], y=df_log["pos_y"], name="Altitude (pos_y)", line=dict(width=2)))
        fig_alt.add_trace(go.Scatter(x=df_log["step"], y=df_log["vel_y"], name="Vertical Speed (vel_y)", line=dict(width=2)))
        fig_alt.update_layout(title="Altitude & Vertical Speed vs. Step", xaxis_title="Step", yaxis_title="Value", height=320)
        st.plotly_chart(fig_alt, use_container_width=True)

    with c2:
        fig_act = go.Figure()
        fig_act.add_trace(go.Scatter(x=df_log["step"], y=df_log["action"], mode="lines", name="Action ID", line=dict(shape="hv")))
        fig_act.update_layout(
            title="Thruster Control Commands",
            xaxis_title="Step",
            yaxis=dict(tickmode="array", tickvals=[0, 1, 2, 3], ticktext=["None", "Left", "Main", "Right"]),
            height=320,
        )
        st.plotly_chart(fig_act, use_container_width=True)

    st.download_button(
        label="Download This Flight's Telemetry (CSV)",
        data=df_log.to_csv(index=False).encode("utf-8"),
        file_name=f"lunar_flight_seed_{seed}.csv",
        mime="text/csv",
    )
else:
    frame_slot.info("Adjust gravity or crosswind in the sidebar, then click **Run Autopilot Simulation**.")