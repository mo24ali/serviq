import streamlit as st


def render_sidebar():
    st.sidebar.title("Serviq")
    st.sidebar.caption("Customer support assistant powered by a fine-tuned language model.")
    if st.sidebar.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
