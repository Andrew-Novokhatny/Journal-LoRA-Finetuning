#!/usr/bin/env python3
"""Journal entry UI that drives the fine-tuned MLX adapters."""

import atexit
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

BASE_DIR = Path(__file__).resolve().parent.parent
MLX_SERVER_SCRIPT = BASE_DIR / "mlx_model_server_optimized.py"
MLX_SERVER_LOG = MLX_SERVER_SCRIPT.with_name("mlx_server.log")
JOURNAL_CHAT_ENDPOINT = "http://localhost:11435/api/chat"
MLX_HEALTH_ENDPOINT = "http://localhost:11435/health"
MLX_STATUS_ENDPOINT = "http://localhost:11435/api/status"
MLX_SHUTDOWN_ENDPOINT = "http://localhost:11435/api/shutdown"
MLX_PERFORMANCE_ENDPOINT = "http://localhost:11435/performance"
SERVER_LOG_HANDLES = []
SERVER_START_ATTEMPTS = 45
SERVER_START_DELAY_SECONDS = 2

JOURNAL_MODEL_PRESETS = {
    "llama3_ft_v2": {
        "label": "Llama 3 · Journal v2",
        "endpoint": JOURNAL_CHAT_ENDPOINT,
        "request_name": "journal-llama3-v2",
        "description": "Primary journaling adapter trained on the v2 bullet-to-narrative corpus.",
    },
    "gemma_ft_v2": {
        "label": "Gemma · Journal v2",
        "endpoint": JOURNAL_CHAT_ENDPOINT,
        "request_name": "journal-gemma-v2",
        "description": "Warmer tone and extra reflection layers tuned on the Gemma backbone.",
    },
}

DEFAULT_JOURNAL_MODEL_KEY = "llama3_ft_v2"


def _close_log_handles():
    for process, handle in SERVER_LOG_HANDLES:
        try:
            if process.poll() is None:
                process.terminate()
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass
    SERVER_LOG_HANDLES.clear()


atexit.register(_close_log_handles)


def check_model_server(timeout: float = 1.5) -> bool:
    try:
        response = requests.get(MLX_HEALTH_ENDPOINT, timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def start_model_server_background() -> bool:
    """Launch the optimized MLX server if it is not already running."""

    if check_model_server():
        return True

    if not MLX_SERVER_SCRIPT.exists():
        logger.error("MLX server script missing at %s", MLX_SERVER_SCRIPT)
        return False

    try:
        MLX_SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(MLX_SERVER_LOG, "a")
        log_handle.write(f"\n=== Journal server launch {datetime.now().isoformat()} ===\n")
        log_handle.flush()
        process = subprocess.Popen(
            [sys.executable, str(MLX_SERVER_SCRIPT)],
            cwd=str(MLX_SERVER_SCRIPT.parent),
            stdout=log_handle,
            stderr=log_handle,
            start_new_session=True,
        )
        SERVER_LOG_HANDLES.append((process, log_handle))
        logger.info("Spawned MLX journal server (pid=%s)", process.pid)
    except Exception as exc:
        logger.exception("Failed to start MLX server: %s", exc)
        return False

    for attempt in range(SERVER_START_ATTEMPTS):
        time.sleep(SERVER_START_DELAY_SECONDS)
        if check_model_server():
            logger.info("MLX server healthy after %ss", (attempt + 1) * SERVER_START_DELAY_SECONDS)
            return True
    logger.error("MLX server failed to report healthy within %ss", SERVER_START_ATTEMPTS * SERVER_START_DELAY_SECONDS)
    return False


def shutdown_model():
    if not check_model_server():
        return {"status": "inactive", "message": "Model already offline"}
    try:
        response = requests.post(MLX_SHUTDOWN_ENDPOINT, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        logger.error("Shutdown request failed: %s", exc)
        return {"status": "error", "message": str(exc)}
    except ValueError:
        return {"status": "error", "message": "Invalid shutdown response"}


def get_server_status():
    try:
        response = requests.get(MLX_STATUS_ENDPOINT, timeout=5)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def get_performance_stats():
    try:
        response = requests.get(MLX_PERFORMANCE_ENDPOINT, timeout=5)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def get_journal_response(prompt, model_key, max_tokens=6000, temperature=0.85, top_p=0.98):
    """
    Sends a prompt to your fine-tuned journal model and gets a response.
    Returns (content, error) tuple - content is None if error occurred
    """
    try:
        config = JOURNAL_MODEL_PRESETS.get(model_key, JOURNAL_MODEL_PRESETS[DEFAULT_JOURNAL_MODEL_KEY])
        payload = {
            "model": config["request_name"],
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p
        }
        
        # Debug: Show what we're sending
        st.info(
            f"🔍 Debug: {config['label']} | prompt chars={len(prompt)} | max_tokens={max_tokens}"
        )
        
        response = requests.post(config["endpoint"], json=payload, timeout=180)  # Extended timeout for longer, more thoughtful responses
        response.raise_for_status()
        
        # Debug: Show what we got back
        response_data = response.json()
        content = response_data["message"]["content"]
        
        # Check if response was truncated or has completion info
        if "performance" in response_data:
            perf = response_data["performance"]
            st.info(f"🔍 Server response: {len(content)} chars, performance data: {perf}")
        else:
            st.info(f"🔍 Server response: {len(content)} chars, no performance data")
            
        return content, None  # Success: return content and no error
    except requests.exceptions.RequestException as e:
        return None, str(e)
    except (KeyError, json.JSONDecodeError) as e:
        return None, f"Unexpected response format: {e}"

st.set_page_config(page_title="Journal", page_icon="✍️")

# Initialize session state for parameters
if 'journal_model_key' not in st.session_state:
    st.session_state.journal_model_key = DEFAULT_JOURNAL_MODEL_KEY
if 'max_tokens' not in st.session_state:
    st.session_state.max_tokens = 6000
if 'temperature' not in st.session_state:
    st.session_state.temperature = 0.85
if 'top_p' not in st.session_state:
    st.session_state.top_p = 0.98

    # Custom CSS for dark theme with professional styling
st.markdown("""
<style>
    /* Overall dark theme for the app */
    .stApp {
        background: linear-gradient(135deg, #0f0f0f 0%, #1a1a1a 100%);
        color: white;
    }
    
    /* Dark theme colors matching your memory panel */
    .dark-panel {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid #404040;
        color: white;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #2a2a2a 0%, #3a3a3a 100%);
        border-radius: 8px;
        padding: 15px;
        margin: 8px 0;
        border: 1px solid #505050;
        text-align: center;
    }
    
    .metric-title {
        color: #cccccc;
        font-size: 14px;
        margin-bottom: 5px;
    }
    
    .metric-value {
        color: white;
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 5px;
    }
    
    .metric-delta {
        background: #27ae60;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    
    .memory-bar {
        display: flex;
        width: 100%;
        height: 40px;
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        margin: 15px 0;
    }
    
    .memory-segment {
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 14px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
    }
    
    .status-card {
        background: linear-gradient(135deg, #1f4e79 0%, #2980b9 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        margin: 15px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
    
    .success-badge {
        background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: bold;
        display: inline-block;
        margin: 5px 0;
    }
    
    .section-header {
        color: white;
        font-size: 20px;
        font-weight: bold;
        margin: 20px 0 10px 0;
        padding: 10px 0;
        border-bottom: 2px solid #404040;
    }
    
    .bullet-counter {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white;
        padding: 12px 20px;
        border-radius: 8px;
        text-align: center;
        font-weight: bold;
        margin: 15px 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Style text inputs to match dark theme */
    .stTextArea textarea {
        background-color: #2a2a2a !important;
        color: white !important;
        border: 1px solid #404040 !important;
        border-radius: 8px !important;
    }
    
    /* Style buttons to match theme */
    .stButton > button {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: bold !important;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2980b9 0%, #1f4e79 100%) !important;
        box-shadow: 0 4px 12px rgba(52, 152, 219, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("✍️ New Journal Entry")
st.caption("Summarize your entry in bullet points, and your personalized AI will write it in your authentic style.")

# Check model server status
model_running = check_model_server()

# Sidebar for status indicators and controls
with st.sidebar:
    st.markdown('<div class="section-header">🎯 Model Status</div>', unsafe_allow_html=True)
    active_model = JOURNAL_MODEL_PRESETS[st.session_state.get("journal_model_key", DEFAULT_JOURNAL_MODEL_KEY)]
    
    if model_running:
        st.markdown('<div class="success-badge" style="width: 100%; text-align: center; margin: 10px 0;">✅ Model Ready</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="success-badge" style="width: 100%; text-align: center; margin: 10px 0;">🧠 Active Adapter: {active_model["label"]}</div>',
            unsafe_allow_html=True,
        )
        
        status_data = get_server_status()
        if status_data:
            # Memory Distribution in sidebar
            st.markdown('<div class="section-header">💾 Memory</div>', unsafe_allow_html=True)
            memory = status_data['resources']['memory']
            total_gb = memory['total_gb']
            mlx_gb = memory['breakdown']['mlx_model_gb']
            system_gb = memory['breakdown']['system_gb']
            free_gb = memory['breakdown']['free_gb']
            
            # Visual memory bar with dark styling
            mlx_percent = (mlx_gb / total_gb) * 100
            system_percent = (system_gb / total_gb) * 100
            free_percent = (free_gb / total_gb) * 100
            
            st.markdown(f"""
            <div class="memory-bar">
                <div class="memory-segment" style="width: {mlx_percent}%; background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);">
                    MLX {mlx_gb}GB
                </div>
                <div class="memory-segment" style="width: {system_percent}%; background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);">
                    System {system_gb}GB
                </div>
                <div class="memory-segment" style="width: {free_percent}%; background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%);">
                    Free {free_gb}GB
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick Controls in sidebar
        st.markdown('<div class="section-header">🔧 Controls</div>', unsafe_allow_html=True)
        
        if st.button("🔄 Refresh", 
                    type="secondary", 
                    use_container_width=True,
                    help="Refresh server status"):
            st.rerun()
        
        if st.button("🛑 Shutdown", 
                    type="secondary", 
                    use_container_width=True,
                    help="Free RAM by shutting down model"):
            with st.spinner("Shutting down model..."):
                result = shutdown_model()
                if result.get("status") == "success":
                    st.success("✅ Model shut down successfully")
                    st.rerun()
                else:
                    st.error(f"❌ Shutdown failed: {result.get('message', 'Unknown error')}")
    else:
        st.markdown('<div style="background: #e74c3c; color: white; padding: 8px 16px; border-radius: 20px; font-size: 14px; font-weight: bold; text-align: center; margin: 5px 0;">🔴 Model Offline</div>', unsafe_allow_html=True)
        
        # Simple start button in sidebar when offline
        if st.button("🚀 Start Model", 
                    type="primary", 
                    use_container_width=True,
                    help="Start your personalized journal model"):
            with st.spinner("Starting your personalized journal model..."):
                success = start_model_server_background()
                if success:
                    st.success("✅ Model started successfully!")
                    st.rerun()
                else:
                    st.error("❌ Failed to start model")
    
    # Fine-tuned model selection (shared for both states)
    st.markdown('<div class="section-header">🧠 Fine-Tuned Model</div>', unsafe_allow_html=True)
    model_keys = list(JOURNAL_MODEL_PRESETS.keys())
    current_model_key = st.session_state.get("journal_model_key", DEFAULT_JOURNAL_MODEL_KEY)
    try:
        current_index = model_keys.index(current_model_key)
    except ValueError:
        current_index = 0

    def _format_model_option(key: str) -> str:
        preset = JOURNAL_MODEL_PRESETS[key]
        return preset["label"]

    selected_model_key = st.selectbox(
        "Select adapter:",
        options=model_keys,
        index=current_index,
        format_func=_format_model_option,
        help="Choose which journal fine-tune to use for generation",
    )
    st.session_state.journal_model_key = selected_model_key
    st.caption(JOURNAL_MODEL_PRESETS[selected_model_key]["description"])
    
    st.divider()
    
    # Generation Settings in sidebar
    st.markdown('<div class="section-header">⚙️ Generation Settings</div>', unsafe_allow_html=True)
    
    # Max Tokens Control with session state
    max_tokens = st.selectbox(
        "🎯 **Max Tokens**",
        options=[2000, 4000, 6000, 8000, 10000, 12000, 15000],
        index=2,  # Default to 6000
        key="max_tokens_selector"
    )
    st.session_state.max_tokens = max_tokens
    
    # Temperature Control with session state
    temperature = st.slider(
        "🌡️ Creativity",
        min_value=0.1,
        max_value=1.0,
        value=st.session_state.temperature,
        step=0.1,
        help="Higher = more creative/varied",
        key="temperature_slider"
    )
    st.session_state.temperature = temperature
    
    # Top-p Control with session state
    top_p = st.slider(
        "🎯 Focus",
        min_value=0.1,
        max_value=1.0,
        value=st.session_state.top_p,
        step=0.1,
        help="Lower = more focused responses",
        key="top_p_slider"
    )
    st.session_state.top_p = top_p
    
    # Reset to defaults button
    if st.button("🔄 Reset to Defaults", help="Reset all parameters to default values"):
        st.session_state.max_tokens = 6000
        st.session_state.temperature = 0.85
        st.session_state.top_p = 0.98
        st.rerun()
    
    # Display current settings with real-time updates
    st.markdown(f"""
    <div class="metric-card" style="margin-top: 15px;">
        <div class="metric-title">Active Settings</div>
        <div style="color: #cccccc; font-size: 12px;">
            Tokens: {st.session_state.max_tokens}<br>
            Creativity: {st.session_state.temperature}<br>
            Focus: {st.session_state.top_p}
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main content area - journal input comes first now
if not model_running:
    st.info("👆 **Start your model in the sidebar to begin writing**")

# --- 1. Write Summary (moved to top, made primary) ---
st.markdown('<div class="section-header">📝 List Your Day\'s Events</div>', unsafe_allow_html=True)
st.write("Write as many bullet points as you'd like - your model excels at transforming detailed lists into rich journal entries!")

new_text = st.text_area(
    "Your bullet points:",
    height=350,
    label_visibility="collapsed",
    placeholder="List your day's events with bullet points:\n\n• Woke up feeling rested after a good night's sleep\n• Had coffee while reading the morning news\n• Walked to work, noticed the beautiful autumn colors\n• Team meeting went well, presented project updates\n• Lunch with Sarah, discussed her upcoming travel plans\n• Productive afternoon finishing the quarterly report\n• Called mom on the way home\n• Made dinner using that new recipe\n• Watched a documentary about space exploration\n• Read a few chapters before bed\n\n(Add as many details as you want - your model handles complex days beautifully!)"
)

# Bullet point counter with enhanced styling
bullet_count = 0
if new_text and new_text.strip():
    bullet_count = len([line for line in new_text.split('\n') if line.strip().startswith('-') or line.strip().startswith('•')])
    if bullet_count > 0:
        if bullet_count >= 35:
            badge_color = "linear-gradient(135deg, #27ae60 0%, #2ecc71 100%)"
            badge_text = f"🎉 {bullet_count} bullets - Perfect for complex narratives!"
        elif bullet_count >= 20:
            badge_color = "linear-gradient(135deg, #3498db 0%, #2980b9 100%)"
            badge_text = f"✨ {bullet_count} bullets - Great for rich, detailed entries!"
        elif bullet_count >= 10:
            badge_color = "linear-gradient(135deg, #f39c12 0%, #e67e22 100%)"
            badge_text = f"📝 {bullet_count} bullets - Good foundation for your entry!"
        else:
            badge_color = "linear-gradient(135deg, #e74c3c 0%, #c0392b 100%)"
            badge_text = f"📝 {bullet_count} bullets - Add more for richer details!"
            
        st.markdown(f"""
        <div class="bullet-counter" style="background: {badge_color};">
            {badge_text}
        </div>
        """, unsafe_allow_html=True)

# --- 2. Generate Full Journal Entry ---
st.markdown('<div class="section-header">🤖 Generate Your Complete Journal Entry</div>', unsafe_allow_html=True)

# Generation button with better styling and placement
generate_col1, generate_col2, generate_col3 = st.columns([1, 2, 1])

with generate_col2:
    # Centered, prominent generation button
    generation_button = st.button(
        "✨ Write My Full Journal Entry", 
        disabled=not model_running,
        type="primary",
        use_container_width=True,
        help="Transform your bullet points into a complete journal entry"
    )

# Handle button states with better user feedback
if generation_button:
    if not model_running:
        st.error("🚫 Please start your journal model first using the controls in the sidebar.")
    elif not new_text or not new_text.strip():
        st.warning("⚠️ Please provide some bullet points for your journal entry.")
    else:
        with st.spinner("🎯 Your fine-tuned adapter is crafting a comprehensive journal entry...\n\n🧠 Personal style infusion\n🔄 Bullet expansion into narrative\n📚 Long-form structuring with context\n\nThis may take 45-90 seconds for complex, detailed responses."):
            # Show which parameters are being used
            active_model = JOURNAL_MODEL_PRESETS[st.session_state.journal_model_key]
            st.info(
                f"🎛️ Model: {active_model['label']} | Tokens: {st.session_state.max_tokens} | "
                f"Creativity: {st.session_state.temperature} | Focus: {st.session_state.top_p}"
            )
            
            # Add progress indicator with new model context
            progress_placeholder = st.empty()
            progress_placeholder.info("⏳ Generating in your journal voice—expanding each bullet into rich narrative...")
            
            # Prompt optimized for the current adapter
            prompt = f"""You are my personal journal writing assistant, trained on my authentic writing style from thousands of my journal entries. Transform these bullet points into a complete, detailed journal entry that sounds exactly like me.

Use my learned writing patterns to create a flowing, introspective entry that:
- Captures my authentic voice and emotional depth
- Expands each bullet with rich sensory details and personal reflections
- Connects events naturally with smooth transitions
- Includes my typical internal dialogue and thought patterns
- Maintains the chronological flow while adding context and backstory
- Uses my characteristic vocabulary and expression style

For each bullet point, expand with:
- Atmospheric details and sensory descriptions
- My emotional responses and internal thoughts
- Context about people, places, and conversations
- Personal insights and connections between experiences
- Natural narrative bridges between different parts of the day

Bullet points from my day:
{new_text}

Write this as one complete, authentic journal entry in my personal style:"""
            
            # Use sidebar parameters for generation
            result = get_journal_response(
                prompt,
                st.session_state.journal_model_key,
                st.session_state.max_tokens,
                st.session_state.temperature,
                st.session_state.top_p,
            )
            
            # Handle the (content, error) tuple response
            content, error_msg = result
            
            if error_msg:
                progress_placeholder.empty()
                st.error(f"❌ **Generation Failed**\n\n{error_msg}")
                st.info("💡 **Troubleshooting:**\n- Check if your model server is running\n- Try reducing the max tokens setting\n- Ensure your input isn't too long")
            elif content:
                progress_placeholder.empty()
                
                # Success! Display the beautiful journal entry with enhanced styling
                st.success("✨ **Your Journal Entry is Ready!**")
                
                # Count words and characters for user feedback
                word_count = len(content.split())
                char_count = len(content)
                
                # Quality indicator based on output length and bullet count
                if word_count >= 2000 and bullet_count >= 30:
                    quality_badge = "🏆 MASTERPIECE"
                    quality_color = "#27ae60"
                elif word_count >= 1500 and bullet_count >= 20:
                    quality_badge = "✨ EXCELLENT"
                    quality_color = "#3498db"
                elif word_count >= 1000 and bullet_count >= 10:
                    quality_badge = "👍 GREAT"
                    quality_color = "#f39c12"
                else:
                    quality_badge = "📝 GOOD"
                    quality_color = "#95a5a6"
                
                # Display metrics with quality indicator
                metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
                
                with metrics_col1:
                    st.metric("Words Generated", f"{word_count:,}")
                with metrics_col2:
                    st.metric("Characters", f"{char_count:,}")
                with metrics_col3:
                    st.metric("From Bullets", bullet_count)
                with metrics_col4:
                    st.markdown(f"""
                    <div style="background: {quality_color}; color: white; padding: 8px 12px; 
                                border-radius: 8px; text-align: center; font-weight: bold; margin-top: 8px;">
                        {quality_badge}
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display the actual journal entry with beautiful formatting
                st.markdown("### 📖 Your Journal Entry")
                
                # Create a beautiful text container with dark styling
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #2a2a2a 0%, #3a3a3a 100%); 
                           padding: 30px; border-radius: 12px; border: 1px solid #505050; 
                           margin: 20px 0; line-height: 1.8; font-size: 16px; color: #ffffff;">
                    {content.replace(chr(10), '<br><br>')}
                </div>
                """, unsafe_allow_html=True)
                
                # Copy to clipboard functionality
                st.markdown("### 📋 Copy Your Entry")
                st.text_area("Copy this text:", value=content, height=100, help="Select all and copy to save your journal entry")
                
                # Performance info (simplified)
                if st.checkbox("📊 Show generation details", help="View technical details about the generation"):
                    perf_data = get_performance_stats()
                    if perf_data:
                        st.json(perf_data)
                
            else:
                progress_placeholder.empty()
                st.error("❌ **Unexpected Error**: No content received and no error message. Please try again.")

st.divider()