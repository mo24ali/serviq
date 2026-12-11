import streamlit as st


def render_chat(messages, on_submit):
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("How can I help you?")
    if prompt:
        on_submit(prompt)
