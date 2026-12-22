
import uuid
import time
import streamlit as st

from api_client import upload_pdf_to_backend, ask_backend
from ui_helpers import display_chat_history


# Page configuration
st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄"
)

st.title("Chat with PDF")
st.caption("Upload a PDF and ask questions about its content.")


# Initialize session state
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# PDF upload
uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file and st.session_state.doc_id is None:

    start_time = time.perf_counter()

    with st.spinner("Processing PDF"):
        response = upload_pdf_to_backend(uploaded_file)

    elapsed_time = time.perf_counter() - start_time

    if response.get("status") == "success":

        st.session_state.doc_id = response.get("doc_id")

        # Temporary success notification
        st.toast(
            f"PDF loaded successfully!",
            icon="✅"
        )

    else:
        st.sidebar.error(
            response.get("message", "Failed to process PDF.")
        )



# Chat interface
if st.session_state.doc_id:

    # Display previous conversation
    display_chat_history()

    # Automatically clears after submission
    user_input = st.chat_input(
        "Ask a question about the document..."
    )

    if user_input and user_input.strip():

        question = user_input.strip()

        # Display the question immediately
        with st.chat_message("user"):
            st.markdown(question)

        start_time = time.perf_counter()

        # Display processing indicator below the question
        with st.chat_message("assistant"):

            with st.spinner(
                "Retrieving context and generating answer..."
            ):

                response = ask_backend(
                    st.session_state.doc_id,
                    st.session_state.session_id,
                    question
                )

        elapsed_time = time.perf_counter() - start_time

        if response.get("status") == "success":

            st.session_state.chat_history.append(
                (question, response["answer"])
            )

            st.session_state.last_response_time = elapsed_time

            st.rerun()

        else:
            st.error(
                response.get("message", "Something went wrong.")
            )

    # # Display latest response time
    # if "last_response_time" in st.session_state:

    #     st.caption(
    #         f"Last response generated in "
    #         f"{st.session_state.last_response_time:.2f} seconds."
    #     )

else:
    st.write(
        "### Please upload a PDF to start the conversation."
    )
