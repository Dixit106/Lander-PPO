import tempfile
import gymnasium as gym
import imageio 
import numpy as np
import streamlit as st
from stable_baselines3 import PPO 

st.set_page_config(page_title="Lander-PPO Simulator Demo", page_icon="🚀", layout="centered")


class HurricaneWrapper(gym.Wrapper):
    """Injecting random horizontal microbursts and vertical downdrafts into the Box2D lander."""
    def __init__(self, env, gust_prob=0.0, gust_force=0.0):
        super().__init__(env)
        self.gust_prob = gust_prob 
        self.gust_force = gust_force 

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lander = self.env.unwrapped.lander

        if lander is not None and self.gust_prob > 0 and np.random.rand() < self.gust_prob:
            force_x = np.random.uniform(-self.gust_force, self.gust_force)
            force_y = np.random.uniform(-self.gust_force * 0.5, 0.0)
            lander.ApplyForceToCenter((force_x, force_y), wake=True)

        return obs, reward, terminated, truncated, info 

@st.cache_resource 
def load_agent():
    return PPO.load("models/ppo_lunar_lander")

PLANETS = {
    "Earth (Default: -10.0 m/s²)": -10.0,
    "Mars (-3.72 m/s²)": -3.72,
    "Moon (-1.62 m/s²)": -1.62,
}

WEATHER_TIERS = {
    "Clear Skies": {"enable_wind": False, "wind_power": 0.0, "turbulence": 0.0, "gust_prob": 0.0, "gust_force": 0.0},
    "Breezy": {"enable_wind": True, "wind_power": 10.0, "turbulence": 1.0, "gust_prob": 0.02, "gust_force": 10.0},
    "Gale Force": {"enable_wind": True, "wind_power": 15.0, "turbulence": 1.5, "gust_prob": 0.05, "gust_force": 25.0},
    "Category 5 Hurricane": {"enable_wind": True, "wind_power": 20.0, "turbulence": 2.0, "gust_prob": 0.10, "gust_force": 45.0},
}

st.title("Lander-PPO: Zero-Shot Physics Stress Test")
st.markdown(
    "Watch a **3M-step PPO AI agent** (trained only on calm Earth physics) adapt in real time "
    "to alien planetary gravities and chaotic hurricane microbursts."
)

col1, col2 = st.columns(2)
with col1:
    selected_planet = st.selectbox("Planetary Gravity", list(PLANETS.keys()))
with col2:
    selected_weather = st.selectbox("Weather Tier", list(WEATHER_TIERS.keys()))

seed_input = st.number_input("Terrain Seed (0 = Random)", min_value=0, max_value=99999, value=0, step=1)

if st.button("Launch Simulation", type="primary", use_container_width=True):
    model = load_agent()
    gravity = PLANETS[selected_planet]
    weather = WEATHER_TIERS[selected_weather]

    base_env = gym.make(
        "LunarLander-v3",
        render_mode="rgb_array",
        gravity=gravity,
        enable_wind=weather["enable_wind"],
        wind_power=weather["wind_power"],
        turbulence_power=weather["turbulence"],
    )
    env = HurricaneWrapper(
        base_env,
        gust_prob=weather["gust_prob"],
        gust_force=weather["gust_force"],
    )

    with st.spinner("Running physics simulation and render flight telemetry..."):
        seed = None if seed_input == 0 else int(seed_input)
        obs, _=env.reset(seed=seed)
        frames = []
        total_reward = 0.0
        steps = 0
        done = False 

        while not done and steps < 1000:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

            action, _= model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward 
            steps += 1
            done = terminated or truncated 

        final_frame = env.render()
        if final_frame is not None:
            frames.append(final_frame)
        env.close()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            video_path = tmp_file.name 

        imageio.mimsave(
            video_path,
            frames,
            fps = 50,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )

    #display telemetry metrics
    m1, m2, m3 = st.columns(3)
    status = "Safe Landing" if total_reward >= 200 else("Rough Touchdown" if total_reward > 0 else "Crash")
    m1.metric("Flight Outcome", status)
    m2.metric("Final Score", f"{total_reward:.1f}")
    m3.metric("Flight Duration", f"{steps} steps")

    st.video(video_path)