import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import requests
from pathlib import Path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="World Forge",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------
# SESSION STATE
# --------------------------------

if "result" not in st.session_state:
    st.session_state.result = None

if "current_frame" not in st.session_state:
    st.session_state.current_frame = str(
        Path(__file__).resolve().parent
        / "data"
        / "frames"
        / "episode_000_frame_00.png"
    )

# --------------------------------
# PROJECT HEADER
# --------------------------------

st.title("🌍 World Forge")

st.subheader(
    "Action-Conditioned Generative World Model Simulator"
)

st.write(
    "Explore virtual environments, perform actions, "
    "and observe how the world changes through AI."
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Simulation Controls")

environment = st.sidebar.selectbox(
    "Select Environment",
    ["Warehouse Simulation"]
)

scenario = st.sidebar.selectbox(
    "Select Scenario",
    ["Normal", "High Activity", "Emergency"]
)

if st.sidebar.button("Reset Simulation"):
    st.session_state.result = None

    st.session_state.current_frame = str(
        Path(__file__).resolve().parent
        / "data"
        / "frames"
        / "episode_000_frame_00.png"
    )

    st.rerun()

# --------------------------------
# SIMULATION INPUT
# --------------------------------

st.header("Simulation Input")

initial_state = st.text_area(
    "Describe the Initial Environment",
    placeholder="Example: A city road with three cars and normal traffic."
)

action = st.text_area(
    "Enter Your Action",
    placeholder="Example: Increase the speed of the red car and turn left."
)

# --------------------------------
# SIMULATION BUTTON – FASTAPI CONNECTION
# --------------------------------

API_URL = "http://127.0.0.1:8000/action"

if st.button("▶ Run Simulation", use_container_width=True):

    if initial_state.strip() and action.strip():

        try:
            with st.spinner("Connecting to World Forge backend..."):

                response = requests.post(
                    API_URL,
                    json={
                        "instruction": action,
                        "image_path": st.session_state.current_frame
                    },
                    timeout=120
                )

                response.raise_for_status()
                backend_result = response.json()

            if backend_result.get("success"):

                prediction = backend_result.get("prediction", {})
                predicted_path = prediction.get("prediction_path")

                if predicted_path:
                    st.session_state.current_frame = predicted_path

                st.session_state.result = {
                    "environment": environment,
                    "scenario": scenario,
                    "initial": initial_state,
                    "action": action,
                    "backend_response": backend_result
                }

                st.success("Simulation response received successfully!")
                st.rerun()

            else:
                st.error(
                    backend_result.get(
                        "message",
                        "The backend could not process the instruction."
                    )
                )

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the backend. Please make sure FastAPI is running.")

        except requests.exceptions.Timeout:
            st.error("The backend request timed out.")

        except requests.exceptions.RequestException as error:
            st.error(f"Backend request failed: {error}")

    else:
        st.warning("Please enter both the initial environment and action.")

# --------------------------------
# SIMULATION RESULTS
# --------------------------------

st.header("Simulation Results")

if st.session_state.result:

    result = st.session_state.result
    backend_result = result["backend_response"]
    st.subheader("Backend Debug Information")
    st.json(backend_result)
    prediction = backend_result.get("prediction", {})

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Initial Environment")
        st.info(result["initial"])

    with col2:
        st.subheader("Updated Environment")

        st.success("Prediction generated successfully!")

        st.write("Action:", backend_result["action"])
        st.write("Parameters:", backend_result["parameters"])

        st.write("Updated State:")
        st.json(backend_result.get("state"))

else:

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Initial Environment")
        st.info("Initial environment will appear here.")

    with col2:
        st.subheader("Updated Environment")
        st.info("Updated environment will appear here.")

# --------------------------------
# AI GENERATED DESCRIPTION
# --------------------------------

st.divider()

st.header("🤖 AI Generated Description")

if st.session_state.result:

    result = st.session_state.result
    backend_result = result["backend_response"]

    st.subheader("Simulation Summary")

    st.write("Environment:", result["environment"])
    st.write("Scenario:", result["scenario"])
    st.write("User Action:", result["action"])

    st.divider()

    st.subheader("Environment Changes")

    st.info(backend_result.get(
        "explanation",
        "No explanation available."
    ))

    st.caption("Explanation generated through the FastAPI backend.")

else:

    st.info("Run a simulation to generate an AI explanation.")

# --------------------------------
# ENVIRONMENT VISUALIZATION
# --------------------------------

st.divider()

st.header("🌍 Environment Visualization")

if st.session_state.result:

    backend_result = st.session_state.result["backend_response"]
    prediction = backend_result.get("prediction", {})

    prediction_path = prediction.get("prediction_path")

    initial_frame = (
        Path(__file__).resolve().parent
        / "data"
        / "frames"
        / "episode_000_frame_00.png"
    )

    st.subheader("Before and After Comparison")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Initial Environment")

        if initial_frame.exists():
            st.image(
                str(initial_frame),
                caption="Original Warehouse Environment",
                use_container_width=True
            )
        else:
            st.warning("Initial environment image not found.")

    with col2:

        st.write("Predicted Environment")

        if prediction_path and Path(prediction_path).exists():

            st.image(
                prediction_path,
                caption="PyTorch Predicted Next Frame",
                use_container_width=True
            )

        else:
            st.warning("Predicted image not found.")

else:

    st.info("Run a simulation to view environment visualizations.")
# --------------------------------
# SIMULATION ANALYTICS
# --------------------------------

st.divider()

st.header("📊 Simulation Analytics")

if "simulation_history" not in st.session_state:
    st.session_state.simulation_history = []

if st.session_state.result:

    # Avoid adding duplicate entries on every rerun
    if not st.session_state.simulation_history or (
        st.session_state.simulation_history[-1]["Action"]
        != st.session_state.result["action"]
    ):

        st.session_state.simulation_history.append({
            "Environment": st.session_state.result["environment"],
            "Action": st.session_state.result["action"]
        })

if st.session_state.simulation_history:

    import pandas as pd
    import plotly.express as px

    df = pd.DataFrame(
        st.session_state.simulation_history
    )

    chart_data = (
        df.groupby("Environment")
        .size()
        .reset_index(name="Number of Simulations")
    )

    fig = px.bar(
        chart_data,
        x="Environment",
        y="Number of Simulations",
        title="Simulations by Environment",
        text="Number of Simulations"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:

    st.info("No simulation analytics available yet.")

# --------------------------------
# SIMULATION HISTORY
# --------------------------------

st.divider()

st.header("📜 Simulation History")

if "simulation_history" not in st.session_state:
    st.session_state.simulation_history = []

history = st.session_state.simulation_history

if history:

    import pandas as pd

    df = pd.DataFrame(history)

    # Add simulation IDs
    df.insert(
        0,
        "Simulation ID",
        range(1, len(df) + 1)
    )

    st.subheader("Previous Simulations")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # Download history
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Simulation History",
        data=csv,
        file_name="world_forge_history.csv",
        mime="text/csv"
    )

    # Clear history
    if st.button("🗑 Clear Simulation History"):

        st.session_state.simulation_history = []

        st.rerun()

else:

    st.info(
        "No simulation history available. "
        "Run your first simulation to create history."
    )

