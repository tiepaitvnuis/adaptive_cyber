"""
app.py — RL-Based Incident Response System Dashboard
Giao diện chính: 4 tabs với Live Simulation tab là trung tâm.
"""

import time
import random
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from stable_baselines3 import PPO
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from school_env import SchoolIRSWrapper, HOST_WEIGHTS, HOSTS as ENV_HOSTS
from config import HOSTS, MODEL_PATH

# ═══════════════════════════════════════════════════════════════════════════
# CẤU HÌNH TRANG
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RL-Based IRS Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — Dark Cyber Theme
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Global ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
    background-color: #0e1117 !important;
    color: #e0e0e0 !important;
}
/* Base header styles */
h1, h2, h3, h4, h5, h6, p, span, div {
    color: #e0e0e0 !important;
}

/* ── Tab styling ────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(14, 17, 23, 0.6);
    border-radius: 12px;
    padding: 4px;
    backdrop-filter: blur(10px);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 10px 24px;
    font-weight: 600;
    font-size: 14px;
    color: #9ca3af;
    background: transparent;
    border: none;
    transition: all 0.3s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #00d4aa 0%, #00b4d8 100%) !important;
    color: #0e1117 !important;
    font-weight: 700;
    box-shadow: 0 0 20px rgba(0, 212, 170, 0.3);
}

/* ── Metric cards ───────────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(145deg, #1a1f2e 0%, #0e1117 100%);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 18px 16px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
.metric-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 32px;
    font-weight: 700;
    line-height: 1.1;
}

/* ── Log terminal ───────────────────────────────────────────────────── */
.log-terminal {
    background: #0a0d12;
    border: 1px solid rgba(0, 212, 170, 0.15);
    border-radius: 12px;
    padding: 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    line-height: 1.7;
    height: 380px;
    max-height: 380px;
    overflow-y: auto;
    box-shadow: inset 0 2px 10px rgba(0,0,0,0.4);
}
.log-line { padding: 1px 0; }
.log-step { color: #555; font-size: 11px; }
.log-clean  { color: #00ff88; }
.log-alert  { color: #ffaa00; }
.log-critical { color: #ff4444; font-weight: 600; }
.log-action { color: #00d4ff; }
.log-sep    { color: #333; }

/* ── Section headers ────────────────────────────────────────────────── */
.section-header {
    font-size: 16px;
    font-weight: 700;
    color: #e0e0e0;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Sidebar ────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1117 0%, #151b28 100%);
    border-right: 1px solid rgba(255,255,255,0.05);
}

/* ── Plotly chart container ─────────────────────────────────────────── */
.chart-container {
    background: rgba(14, 17, 23, 0.5);
    border: 1px solid rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 8px;
}

/* Hide default streamlit padding for cleaner look */
.block-container { 
    padding-top: 2rem !important; 
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 98% !important;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# KHỞI TẠO SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════
if "env" not in st.session_state:
    st.session_state.env = SchoolIRSWrapper()
    st.session_state.model = PPO.load(MODEL_PATH)
    st.session_state.obs, _ = st.session_state.env.reset()
    st.session_state.logs = []
    st.session_state.running = False
    st.session_state.total_reward = 0.0
    st.session_state.step = 0
    # ── Tracking thêm cho dashboard ──
    st.session_state.action_counts = {"DoNothing": 0, "Investigate": 0, "RESTORE": 0}
    st.session_state.reward_history = []
    st.session_state.alert_count = 0


# ═══════════════════════════════════════════════════════════════════════════
# HÀM TIỆN ÍCH
# ═══════════════════════════════════════════════════════════════════════════

def get_host_status(env, obs):
    """Trả về dict {host: status_str} dựa trên obs + env internal state."""
    statuses = {}
    for i, h in enumerate(HOSTS):
        if env.downtime.get(h, 0) > 0:
            statuses[h] = "DOWNTIME"
        elif obs[i] == 2.0:
            statuses[h] = "COMPROMISED"
        elif obs[i] == 1.0:
            statuses[h] = "ALERT"
        else:
            statuses[h] = "clean"
    return statuses


def draw_network(obs, env):
    """Vẽ sơ đồ mạng với nhãn trạng thái + trọng số."""
    net = Network(height="600px", width="100%", bgcolor="#0a0d12", font_color="white")
    net.force_atlas_2based(
        gravity=-80,
        central_gravity=0.01,
        spring_length=150,
        spring_strength=0.05,
    )

    # Core Switch
    net.add_node(
        "Core_Switch",
        label="Core Switch",
        color="#0078D7",
        shape="database",
        size=35,
        font={"size": 16, "color": "white", "face": "Inter"},
    )

    statuses = get_host_status(env, obs)

    # Màu sắc theo trạng thái
    status_colors = {
        "clean": "#00ff88",
        "ALERT": "#ffaa00",
        "COMPROMISED": "#ff4444",
        "DOWNTIME": "#ff8800",
    }
    status_icons = {
        "clean": "🟩",
        "ALERT": "⚠️",
        "COMPROMISED": "🔴",
        "DOWNTIME": "⏳",
    }

    for i, host in enumerate(HOSTS):
        status = statuses[host]
        color = status_colors[status]
        weight = HOST_WEIGHTS.get(host, 1)
        icon = status_icons[status]
        label = f"{host}\n{icon} {status} (w={weight})"

        size = 30 if status in ("COMPROMISED", "DOWNTIME") else 22
        border_width = 3 if status in ("COMPROMISED", "ALERT") else 1

        net.add_node(
            host,
            label=label,
            color={
                "background": color,
                "border": color,
                "highlight": {"background": "#ffffff", "border": color},
            },
            shape="dot",
            size=size,
            borderWidth=border_width,
            font={"size": 12, "color": "white", "face": "Inter"},
        )
        net.add_edge(
            "Core_Switch",
            host,
            color={"color": "#333", "highlight": color},
            width=2,
        )

    net.save_graph("network_map.html")
    return "network_map.html"


def make_action_chart(action_counts):
    """Biểu đồ phân bố hành động (bar chart)."""
    categories = list(action_counts.keys())
    values = list(action_counts.values())
    colors = ["#6366f1", "#00d4aa", "#ff4444"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=values,
                marker=dict(
                    color=colors,
                    line=dict(width=0),
                ),
                text=values,
                textposition="outside",
                textfont=dict(color="white", size=12, family="JetBrains Mono"),
            )
        ]
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9ca3af", family="Inter"),
        margin=dict(l=20, r=20, t=10, b=30),
        height=200,
        xaxis=dict(
            showgrid=False,
            color="#9ca3af",
            tickfont=dict(size=11),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.04)",
            color="#9ca3af",
        ),
        bargap=0.35,
    )
    return fig


def make_reward_chart(reward_history):
    """Biểu đồ reward theo thời gian (line chart)."""
    if len(reward_history) < 2:
        steps = [0]
        rewards = [0]
    else:
        steps = list(range(len(reward_history)))
        rewards = reward_history

    # Tính cumulative reward
    cumulative = np.cumsum(rewards).tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=cumulative,
            mode="lines",
            line=dict(color="#00d4aa", width=2, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 170, 0.08)",
            name="Cumulative Reward",
        )
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9ca3af", family="Inter"),
        margin=dict(l=20, r=20, t=10, b=30),
        height=200,
        xaxis=dict(
            showgrid=False,
            color="#9ca3af",
            title="Step",
            titlefont=dict(size=11),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.04)",
            color="#9ca3af",
            title="Reward",
            titlefont=dict(size=11),
        ),
        showlegend=False,
    )
    return fig


def render_log_html(logs, max_lines=20):
    """Render log terminal với màu sắc."""
    recent = logs[-max_lines:]
    if not recent:
        return '<div class="log-terminal"><span style="color:#555">Awaiting SIEM events...</span></div>'

    lines_html = []
    for entry in recent:
        if entry.startswith("───"):
            lines_html.append(f'<div class="log-line log-sep">{entry}</div>')
        elif "CLEAN" in entry:
            lines_html.append(f'<div class="log-line log-clean">{entry}</div>')
        elif "ALERT" in entry:
            lines_html.append(f'<div class="log-line log-alert">{entry}</div>')
        elif "CRITICAL" in entry or "COMPROMISED" in entry or "GOAL" in entry:
            lines_html.append(f'<div class="log-line log-critical">{entry}</div>')
        elif "AI AGENT" in entry or "→" in entry:
            lines_html.append(f'<div class="log-line log-action">{entry}</div>')
        else:
            lines_html.append(f'<div class="log-line" style="color:#ccc">{entry}</div>')

    return f'<div class="log-terminal">{"".join(lines_html)}</div>'


def render_metric_card(label, value, color="#00d4aa", icon=""):
    """Render một metric card đẹp."""
    return f"""
    <div class="metric-card">
        <div class="metric-label" style="color:{color};">{icon} {label}</div>
        <div class="metric-value" style="color:{color};">{value}</div>
    </div>
    """


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR — Control Panel
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.markdown("---")

    if st.button("▶️  Start Attack Simulation", use_container_width=True, type="primary"):
        st.session_state.running = True

    if st.button("⏸️  Stop Simulation", use_container_width=True):
        st.session_state.running = False

    if st.button("🔄  Reset Environment", use_container_width=True):
        st.session_state.running = False
        st.session_state.obs, _ = st.session_state.env.reset()
        st.session_state.logs = []
        st.session_state.total_reward = 0.0
        st.session_state.step = 0
        st.session_state.action_counts = {"DoNothing": 0, "Investigate": 0, "RESTORE": 0}
        st.session_state.reward_history = []
        st.session_state.alert_count = 0
        st.rerun()

    st.markdown("---")
    st.markdown("### 📋 Status")
    status_text = "🟢 Running" if st.session_state.running else "⚪ Idle"
    st.markdown(f"**Simulation:** {status_text}")
    st.markdown(f"**Episode Step:** {st.session_state.step} / 200")

    progress = min(st.session_state.step / 200.0, 1.0)
    st.progress(progress)

    st.markdown("---")
    st.markdown(
        '<p style="color:#555;font-size:11px;text-align:center">'
        "RL-Based IRS v1.0 — PPO Agent<br>School Network Scenario</p>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# TABS CHÍNH
# ═══════════════════════════════════════════════════════════════════════════
tab_train, tab_eval, tab_live, tab_materials = st.tabs(
    ["📈 Training Progress", "📊 Evaluation Results", "🖥️ Live Simulation", "📁 Materials"]
)

# ─── TAB 1: Training Progress ────────────────────────────────────────────
with tab_train:
    st.markdown('<div class="section-header">📈 Training Reward Over Episodes</div>', unsafe_allow_html=True)

    try:
        df_train = pd.read_csv("training_rewards.csv")

        # Smoothed reward (rolling average)
        window = 20
        df_train["reward_smooth"] = df_train["reward"].rolling(window=window, min_periods=1).mean()

        fig_train = go.Figure()
        fig_train.add_trace(go.Scatter(
            x=df_train["episode"], y=df_train["reward"],
            mode="lines", name="Raw Reward",
            line=dict(color="rgba(99, 102, 241, 0.25)", width=1),
        ))
        fig_train.add_trace(go.Scatter(
            x=df_train["episode"], y=df_train["reward_smooth"],
            mode="lines", name=f"Smoothed (window={window})",
            line=dict(color="#6366f1", width=2.5),
        ))
        fig_train.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9ca3af", family="Inter"),
            height=450,
            margin=dict(l=40, r=40, t=20, b=40),
            xaxis=dict(title="Episode", showgrid=False, color="#9ca3af"),
            yaxis=dict(title="Episode Reward", showgrid=True, gridcolor="rgba(255,255,255,0.05)", color="#9ca3af"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_train, use_container_width=True)

        # Summary stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Episodes", len(df_train))
        c2.metric("Best Reward", f"{df_train['reward'].max():+.0f}")
        c3.metric("Final Avg (50 ep)", f"{df_train['reward'].tail(50).mean():+.0f}")
        c4.metric("Improvement", f"{df_train['reward'].tail(50).mean() - df_train['reward'].head(50).mean():+.0f}")

    except FileNotFoundError:
        st.info("Chưa có file `training_rewards.csv`. Hãy train model trước.")


# ─── TAB 2: Evaluation Results ───────────────────────────────────────────
with tab_eval:
    st.markdown('<div class="section-header">📊 Evaluation Results Across Training</div>', unsafe_allow_html=True)

    try:
        eval_data = np.load("eval_results/evaluations.npz")
        timesteps = eval_data["timesteps"]
        results = eval_data["results"]  # shape (n_evals, n_episodes)

        mean_rewards = results.mean(axis=1)
        std_rewards = results.std(axis=1)

        fig_eval = go.Figure()
        # Confidence band
        fig_eval.add_trace(go.Scatter(
            x=np.concatenate([timesteps, timesteps[::-1]]),
            y=np.concatenate([mean_rewards + std_rewards, (mean_rewards - std_rewards)[::-1]]),
            fill="toself", fillcolor="rgba(0, 212, 170, 0.1)",
            line=dict(color="rgba(0,0,0,0)"),
            name="± 1 Std Dev",
        ))
        fig_eval.add_trace(go.Scatter(
            x=timesteps, y=mean_rewards,
            mode="lines+markers", name="Mean Eval Reward",
            line=dict(color="#00d4aa", width=2.5),
            marker=dict(size=6, color="#00d4aa"),
        ))
        fig_eval.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9ca3af", family="Inter"),
            height=450,
            margin=dict(l=40, r=40, t=20, b=40),
            xaxis=dict(title="Training Timestep", showgrid=False, color="#9ca3af"),
            yaxis=dict(title="Evaluation Reward", showgrid=True, gridcolor="rgba(255,255,255,0.05)", color="#9ca3af"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        # Summary
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Eval Reward", f"{mean_rewards.max():+.0f}")
        c2.metric("Final Eval Reward", f"{mean_rewards[-1]:+.0f}")
        c3.metric("Eval Episodes", f"{results.shape[1]} per checkpoint")

    except FileNotFoundError:
        st.info("Chưa có file `eval_results/evaluations.npz`. Hãy eval model trước.")


# ─── TAB 3: LIVE SIMULATION ──────────────────────────────────────────────
with tab_live:
    st.markdown('<div class="section-header">🖥️ Live RPPO Agent Simulation</div>', unsafe_allow_html=True)

    # ── Layout chính: Trái (Network) | Phải (Metrics + Charts + Logs) ──
    col_net, col_dash = st.columns([55, 45])

    obs = st.session_state.obs
    env = st.session_state.env

    # ── CỘT TRÁI: Network Topology ──────────────────────────────────────
    with col_net:
        html_file = draw_network(obs, env)
        with open(html_file, "r", encoding="utf-8") as f:
            html_data = f.read()
        components.html(html_data, height=620)

    # ── CỘT PHẢI: Dashboard ─────────────────────────────────────────────
    with col_dash:
        # ── 4 Metric Cards ──
        n_comp = int(sum(1 for x in obs if x == 2.0))
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(render_metric_card(
                "Step", st.session_state.step, "#00b4d8", "🔢"
            ), unsafe_allow_html=True)
        with mc2:
            st.markdown(render_metric_card(
                "Reward", f"{st.session_state.total_reward:+.0f}", "#00d4aa", "💰"
            ), unsafe_allow_html=True)
        with mc3:
            st.markdown(render_metric_card(
                "Comp", n_comp, "#ff4444", "🔴"
            ), unsafe_allow_html=True)
        with mc4:
            st.markdown(render_metric_card(
                "Alert", st.session_state.alert_count, "#ffaa00", "⚠️"
            ), unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # ── 2 Charts ──
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                make_action_chart(st.session_state.action_counts),
                use_container_width=True,
                key="action_chart",
            )
        with ch2:
            st.plotly_chart(
                make_reward_chart(st.session_state.reward_history),
                use_container_width=True,
                key="reward_chart",
            )

        # ── Log Terminal ──
        st.markdown(
            render_log_html(st.session_state.logs, max_lines=22),
            unsafe_allow_html=True,
        )


# ─── TAB 4: Materials ────────────────────────────────────────────────────
with tab_materials:
    st.markdown('<div class="section-header">📁 Project Materials & Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🏗️ System Architecture

    | Component | Description |
    |-----------|-------------|
    | **PPO Agent** | Proximal Policy Optimization agent trained with Stable-Baselines3 |
    | **School Network Env** | Custom Gymnasium environment simulating 6-host school network |
    | **SIEM Dashboard** | Streamlit-based real-time visualization & control panel |

    ### 🌐 Network Hosts

    | Host | Subnet | Weight | Role |
    |------|--------|--------|------|
    | Admin_PC | Admin | 2 | Administrator workstation |
    | Teacher_PC | Admin | 2 | Teacher workstation |
    | Student_PC1 | Student | 1 | Student machine (Red entry point) |
    | Student_PC2 | Student | 1 | Student machine |
    | File_Server | Server | 10 | Critical file storage |
    | Web_Server | Server | 10 | Critical web services |

    ### 🎮 Action Space

    | Action | Description |
    |--------|-------------|
    | 0 — DoNothing | Monitor / Investigate, no intervention |
    | 1–6 — RESTORE | Isolate & restore the targeted host (causes downtime) |

    ### 📐 Reward Design

    - **Step penalty**: −0.5 per step
    - **Successful restore** (compromised host): +5.0
    - **False restore** (clean host): −30.0
    - **Invalid restore** (host in downtime): −15.0
    - **Per-host per-step**: weighted clean bonus / compromised penalty
    """)


# ═══════════════════════════════════════════════════════════════════════════
# AI STEP LOGIC — Chạy khi simulation đang active
# ═══════════════════════════════════════════════════════════════════════════
if st.session_state.running:
    # Model dự đoán hành động
    action, _ = st.session_state.model.predict(st.session_state.obs, deterministic=True)
    action_val = int(action)
    step_num = st.session_state.step

    # ── Phân tích observation → ghi log ──────────────────────────────────
    has_alert = False
    for i, state in enumerate(st.session_state.obs):
        host = HOSTS[i]
        if state == 1.0:
            has_alert = True
            conf = random.randint(60, 85)
            st.session_state.logs.append(
                f"[{step_num}]  ⚠️ ALERT {host} — Anomalous traffic (Conf: {conf}%)"
            )
            st.session_state.alert_count += 1
        elif state == 2.0:
            st.session_state.logs.append(
                f"[{step_num}]  🔴 GOAL {host} IS COMPROMISED!"
            )

    # ── Phân loại & ghi log hành động AI ─────────────────────────────────
    if action_val == 0:
        if has_alert:
            st.session_state.action_counts["Investigate"] += 1
            st.session_state.logs.append(
                f"[{step_num}]  🔍 AI → Investigate (monitoring alerts)"
            )
        else:
            st.session_state.action_counts["DoNothing"] += 1
            st.session_state.logs.append(
                f"[{step_num}]  ✅ AI → DoNothing (network stable)"
            )
    else:
        target_host = HOSTS[action_val - 1]
        st.session_state.action_counts["RESTORE"] += 1
        st.session_state.logs.append(
            f"[{step_num}]  🔴 AI → RESTORE {target_host}"
        )

    # ── Thực thi step ────────────────────────────────────────────────────
    st.session_state.obs, reward, _, truncated, info = st.session_state.env.step(action_val)
    st.session_state.total_reward += reward
    st.session_state.reward_history.append(reward)
    st.session_state.step += 1

    # Kiểm tra trạng thái mạng sau step
    n_comp_after = int(sum(1 for x in st.session_state.obs if x == 2.0))
    if n_comp_after == 0:
        st.session_state.logs.append(f"       🟩 Network CLEAN!")

    st.session_state.logs.append("───────────────────────────────────────")

    # Tạm dừng để mắt người kịp nhìn diễn biến
    time.sleep(0.6)

    # Kết thúc episode?
    if truncated:
        st.session_state.running = False
        st.session_state.logs.append("🏁 ══════ EPISODE FINISHED ══════")
    
    st.rerun()