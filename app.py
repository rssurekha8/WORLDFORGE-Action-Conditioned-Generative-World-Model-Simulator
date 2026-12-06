
import streamlit as st
import plotly.graph_objects as go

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
    [
        "Traffic Simulation",
        "Weather Simulation",
        "City Environment"
    ]
)

scenario = st.sidebar.selectbox(
    "Select Scenario",
    ["Normal", "High Activity", "Emergency"]
)

if st.sidebar.button("Reset Simulation"):
    st.session_state.result = None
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
# SIMULATION BUTTON
# --------------------------------

if st.button("▶ Run Simulation", use_container_width=True):

    if initial_state.strip() and action.strip():

        st.session_state.result = {
            "environment": environment,
            "scenario": scenario,
            "initial": initial_state,
            "action": action
        }

        st.success("Simulation input submitted successfully!")

    else:
        st.warning(
            "Please enter both the initial environment and action."
        )

st.divider()

# --------------------------------
# SIMULATION RESULTS
# --------------------------------

st.header("Simulation Results")

if st.session_state.result:

    result = st.session_state.result

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Initial Environment")

        st.info(result["initial"])

    with col2:

        st.subheader("Updated Environment")

        st.info(
            "The AI-generated updated environment "
            "will appear here after backend integration."
        )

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


# --------------------------------
# AI GENERATED DESCRIPTION
# --------------------------------

st.divider()

st.header("🤖 AI Generated Description")

if st.session_state.result:

    result = st.session_state.result

    st.subheader("Simulation Summary")

    st.write("Environment:", result["environment"])

    st.write("Scenario:", result["scenario"])

    st.write("User Action:", result["action"])

    st.divider()

    st.subheader("Environment Changes")

    # Temporary explanation generator
    if result["environment"] == "Traffic Simulation":

        description = (
            "The traffic environment is being updated based "
            "on the requested action. Vehicle movement and "
            "traffic conditions are expected to change "
            "according to the simulation."
        )

    elif result["environment"] == "Weather Simulation":

        description = (
            "The weather environment is being updated based "
            "on the requested action. Weather conditions "
            "will reflect the selected simulation scenario."
        )

    else:

        description = (
            "The city environment is being updated based "
            "on the requested action. The surrounding "
            "environment may change according to the simulation."
        )

    st.info(description)

    st.caption(
        "Demo explanation – actual AI-generated output "
        "will be integrated through the backend."
    )

else:

    st.info("Run a simulation to generate its explanation.")


# --------------------------------
# ENVIRONMENT VISUALIZATION
# --------------------------------

st.divider()

st.header("Environment Visualization")

if st.session_state.result:

    st.subheader("Before and After Comparison")

    col1, col2 = st.columns(2)

    # Initial Environment Visualization
    with col1:

        st.write("Initial Environment")

        fig1 = go.Figure()

        fig1.add_trace(go.Scatter(
            x=[1, 2, 3],
            y=[1, 1, 1],
            mode="markers+text",
            text=["Car 1", "Car 2", "Car 3"],
            marker=dict(size=30, color="blue")
        ))

        fig1.update_layout(
            title="Original Traffic State",
            xaxis_title="Road Position",
            yaxis_title="Lane",
            height=350
        )

        st.plotly_chart(fig1, use_container_width=True)

    # Updated Environment Visualization
    with col2:

        st.write("Updated Environment")

        fig2 = go.Figure()

        fig2.add_trace(go.Scatter(
            x=[1, 2, 4],
            y=[1, 1, 2],
            mode="markers+text",
            text=["Car 1", "Car 2", "Car 3"],
            marker=dict(size=30, color="green")
        ))

        fig2.update_layout(
            title="Updated Traffic State (Sample)",
            xaxis_title="Road Position",
            yaxis_title="Lane",
            height=350
        )

        st.plotly_chart(fig2, use_container_width=True)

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

