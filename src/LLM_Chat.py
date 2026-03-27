import streamlit as st
import requests
import json
import time
import os
import sys
import subprocess
import atexit
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Page Configuration ---
st.set_page_config(
    page_title="LeBoof's LLM",
    page_icon="🤖",
    layout="wide",
)

# --- LLM Connection ---
# Each entry contains the endpoint plus the exact model identifier that the
# backend expects. Base models continue to route through Ollama (11434) while
# fine-tuned adapters live behind the MLX journal server (11435).
OLLAMA_ENDPOINT = "http://localhost:11434/api/chat"
MLX_JOURNAL_ENDPOINT = "http://localhost:11435/api/chat"

MODEL_PRESETS = {
    "llama3": {
        "label": "Llama 3",
        "endpoint": OLLAMA_ENDPOINT,
        "request_name": "llama3",
        "description": "Default Ollama llama3 chat model",
    },
    "mistral": {
        "label": "Mistral",
        "endpoint": OLLAMA_ENDPOINT,
        "request_name": "mistral",
        "description": "Default Ollama mistral model",
    },
}

DEFAULT_MODEL_KEY = "llama3"
MLX_HEALTH_ENDPOINT = "http://localhost:11435/health"
MLX_SHUTDOWN_ENDPOINT = "http://localhost:11435/api/shutdown"
SERVER_LOG_PATH = Path(__file__).resolve().with_name("mlx_server.log")
SERVER_LOG_HANDLES = []


def check_mlx_server(timeout: float = 1.5) -> bool:
    try:
        response = requests.get(MLX_HEALTH_ENDPOINT, timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def start_mlx_server() -> Tuple[bool, str]:
    if check_mlx_server():
        logger.info("MLX server start requested but already running")
        return True, "Model server already running."

    server_path = os.path.join(os.path.dirname(__file__), "mlx_model_server_optimized.py")
    if not os.path.exists(server_path):
        logger.error("MLX server file missing at %s", server_path)
        return False, f"Server file missing at {server_path}"

    try:
        logger.info("Launching MLX server from %s", server_path)
        SERVER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(SERVER_LOG_PATH, "a")
        log_file.write("\n=== MLX server launch %s ===\n" % datetime.now().isoformat())
        log_file.flush()
        process = subprocess.Popen(
            [sys.executable, server_path],
            cwd=os.path.dirname(server_path),
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )
        SERVER_LOG_HANDLES.append((process, log_file))
        logger.info("Spawned MLX server process; waiting for readiness")
    except Exception as exc:
        logger.exception("Failed to spawn MLX server: %s", exc)
        return False, f"Failed to spawn server: {exc}"

    max_attempts = 30  # allow up to ~60s for the heavy model to load
    for attempt in range(max_attempts):
        time.sleep(2)
        if check_mlx_server():
            logger.info("MLX server healthy after %s seconds", (attempt + 1) * 2)
            return True, "MLX model server is up and ready."
        logger.info("MLX server still starting (attempt %s/%s)", attempt + 1, max_attempts)
    logger.error("MLX server failed to report healthy within %s seconds", max_attempts * 2)
    return False, "Server did not report healthy within 60 seconds."


def stop_mlx_server() -> Tuple[bool, str]:
    if not check_mlx_server():
        logger.info("MLX server stop requested but already stopped")
        return True, "Model server already stopped."
    try:
        logger.info("Requesting MLX server shutdown")
        response = requests.post(MLX_SHUTDOWN_ENDPOINT, timeout=5)
        if response.status_code != 200:
            logger.error("Shutdown endpoint returned HTTP %s", response.status_code)
            return False, f"Shutdown endpoint returned HTTP {response.status_code}"
    except requests.RequestException as exc:
        logger.exception("Error calling shutdown endpoint: %s", exc)
        return False, f"Failed to call shutdown endpoint: {exc}"

    for attempt in range(10):
        time.sleep(1)
        if not check_mlx_server():
            logger.info("MLX server stopped after %s seconds", attempt + 1)
            return True, "MLX model server stopped."
        logger.info("MLX server still responding (attempt %s/10)", attempt + 1)
    logger.error("MLX server still responding after shutdown request")
    return False, "Server still responding after shutdown request."


def cleanup_on_exit() -> None:
    try:
        logger.info("App exiting; attempting MLX shutdown")
        stop_mlx_server()
    except Exception:
        logger.exception("Unexpected error while stopping MLX server during exit")
        pass
    finally:
        for _, handle in SERVER_LOG_HANDLES:
            try:
                handle.close()
            except Exception:
                pass
        SERVER_LOG_HANDLES.clear()


atexit.register(cleanup_on_exit)

# --- Session State Initialization ---
def initialize_session_state():
    """Initializes the session state for chats."""
    if "chats" not in st.session_state:
        st.session_state.chats = []
    if "current_chat_id" not in st.session_state:
        # If no chats, create a new one
        if not st.session_state.chats:
            new_chat_id = f"chat_{int(time.time())}"
            st.session_state.chats.append({
                "id": new_chat_id,
                "title": "New Chat",
                "messages": []
            })
        st.session_state.current_chat_id = st.session_state.chats[0]["id"]

def get_current_chat():
    """Returns the current active chat session."""
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.current_chat_id:
            return chat
    return None

def get_llm_response(prompt, model_key):
    """
    Sends a prompt to the local LLM and gets a response.
    """
    try:
        config = MODEL_PRESETS.get(model_key, MODEL_PRESETS[DEFAULT_MODEL_KEY])
        payload = {
            "model": config["request_name"],
            "messages": [{"role": "user", "content": prompt}],
            "stream": False
        }
        response = requests.post(config["endpoint"], json=payload)
        response.raise_for_status()
        # Assuming the response is JSON and contains the content
        # The actual structure may vary based on your LLM's API
        return response.json()["message"]["content"]
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to LLM: {e}")
        return None
    except (KeyError, json.JSONDecodeError) as e:
        st.error(f"Unexpected response format from LLM: {e}")
        st.error(f"Full response: {response.text}")
        return None

# --- UI Rendering ---
initialize_session_state()

# --- Sidebar ---
with st.sidebar:
    st.header("Model Selection")
    model_keys = list(MODEL_PRESETS.keys())
    # Get index of currently selected model to set default
    current_key = st.session_state.get("selected_model", DEFAULT_MODEL_KEY)
    try:
        current_model_index = model_keys.index(current_key)
    except ValueError:
        current_model_index = 0

    def _model_label(key: str) -> str:
        preset = MODEL_PRESETS[key]
        return f"{preset['label']} ({preset['request_name']})"

    selected_model = st.selectbox(
        "Choose a model:",
        model_keys,
        index=current_model_index,
        format_func=_model_label,
    )
    st.session_state.selected_model = selected_model
    st.caption(MODEL_PRESETS[selected_model]["description"])

    st.header("MLX Server Control")
    mlx_running = check_mlx_server()
    status_emoji = "🟢" if mlx_running else "🔴"
    st.write(f"Status: {status_emoji} {'Running' if mlx_running else 'Stopped'}")

    if st.button("Start MLX Server", disabled=mlx_running):
        with st.spinner("Starting MLX model server..."):
            success, message = start_mlx_server()
        if success:
            st.success(message)
            st.rerun()
        else:
            st.error(message)

    if st.button("Stop MLX Server", disabled=not mlx_running):
        with st.spinner("Stopping MLX model server..."):
            success, message = stop_mlx_server()
        if success:
            st.success(message)
            st.rerun()
        else:
            st.error(message)

    st.header("Chat Controls")
    if st.button("New Chat"):
        new_chat_id = f"chat_{int(time.time())}"
        st.session_state.chats.insert(0, {
            "id": new_chat_id,
            "title": "New Chat",
            "messages": []
        })
        st.session_state.current_chat_id = new_chat_id
        st.rerun()

    if st.button("Clear All Chats"):
        st.session_state.chats = []
        st.session_state.current_chat_id = None
        initialize_session_state() # Create a new blank chat
        st.rerun()

    st.header("Chat History")
    for chat in st.session_state.chats:
        if st.button(chat['title'], key=chat['id']):
            st.session_state.current_chat_id = chat['id']
            st.rerun()


# --- Chat UI ---
st.title("💬 LeBoof's Local LLM Chat")
st.caption("🚀 A Streamlit chatbot powered by your local LLM")

current_chat = get_current_chat()

if current_chat:
    # Display chat messages from history on app rerun
    for message in current_chat["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("What is up?"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        current_chat["messages"].append({"role": "user", "content": prompt})

        # If this is the first message, set the chat title
        if current_chat["title"] == "New Chat":
            current_chat["title"] = prompt[:30] + "..." # Use first 30 chars as title

        # Get and display assistant response
        with st.spinner("Thinking..."):
            response = get_llm_response(prompt, st.session_state.selected_model)
            if response:
                with st.chat_message("assistant"):
                    st.markdown(response)
                # Add assistant response to chat history
                current_chat["messages"].append({"role": "assistant", "content": response})
        st.rerun()
else:
    st.write("No active chat. Please start a new chat from the sidebar.")
