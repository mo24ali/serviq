import streamlit as st


def render_model_selector():
    """Render inference controls and return generation overrides."""
    st.sidebar.subheader("Generation")
    return {
        "max_new_tokens": st.sidebar.slider("Maximum response length", 16, 512, 128, 16),
        "temperature": st.sidebar.slider("Temperature", 0.0, 1.5, 0.7, 0.1),
        "top_p": st.sidebar.slider("Top-p", 0.1, 1.0, 0.9, 0.05),
        "do_sample": st.sidebar.checkbox("Sample responses", value=True),
    }
