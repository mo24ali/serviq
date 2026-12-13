import sys
from pathlib import Path

# Make `streamlit run app/streamlit_app.py` work from a source checkout even
# when the package has not been installed in editable mode.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import streamlit as st

from app.components.chat_interface import render_chat
from app.components.model_selector import render_model_selector
from app.components.sidebar import render_sidebar
from app.services.chatbot_service import backend_info, chat


st.set_page_config(page_title="Serviq Support Assistant", page_icon="💬")
st.title("Serviq Support Assistant")
st.caption("Ask a customer-support question to get started.")

if "messages" not in st.session_state:
    st.session_state.messages = []

render_sidebar()
generation_options = render_model_selector()
st.caption("Inference backend: " + str(backend_info()))


def submit(prompt):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = chat(st.session_state.messages, generation_options)
            st.markdown(answer)
        except Exception as exc:
            st.error(f"Unable to generate a response: {exc}")
            return
    st.session_state.messages.append({"role": "assistant", "content": answer})


render_chat(st.session_state.messages, submit)
