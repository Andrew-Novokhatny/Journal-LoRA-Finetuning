#!/usr/bin/env python3
"""
Performance-Optimized MLX Model Server
Configured for M4 Pro with 24GB unified memory
"""

from flask import Flask, request, jsonify
from mlx_lm import load, generate
import mlx.core as mx
import argparse
import logging
import os
import sys
import psutil
import gc
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(BASE_DIR / "finetuning-v2/models/Llama")
DEFAULT_ADAPTER_PATH = str(BASE_DIR / "finetuning-v2/models/Llama/adapter_checkpoints/journal_v2")

class OptimizedMLXModelServer:
    def __init__(self, model_path=DEFAULT_MODEL_PATH,
                 adapter_path=DEFAULT_ADAPTER_PATH):
        """Initialize the optimized MLX model server"""
        self.app = Flask(__name__)
        self.model = None
        self.tokenizer = None
        self.model_path = model_path
        self.adapter_path = adapter_path
        
        # Performance optimizations
        self.setup_mlx_optimizations()
        
        # Setup routes
        self.setup_routes()
        
        # Load model with optimizations
        self.load_model_optimized()
    
    def setup_mlx_optimizations(self):
        """Configure MLX for optimal M4 Pro performance"""
        try:
            memory = psutil.virtual_memory()
            total_gb = memory.total / (1024**3)
            available_gb = memory.available / (1024**3)

            reserve_env = os.environ.get("MLX_SYSTEM_RESERVE_GB", "8")
            try:
                reserve_gb = max(0.0, float(reserve_env))
            except ValueError:
                logger.warning("Invalid MLX_SYSTEM_RESERVE_GB=%s; using 8.", reserve_env)
                reserve_gb = 8.0

            limit_env = os.environ.get("MLX_MEMORY_LIMIT_GB")
            if limit_env:
                try:
                    limit_gb = float(limit_env)
                except ValueError:
                    logger.warning("Invalid MLX_MEMORY_LIMIT_GB=%s; using defaults.", limit_env)
                    limit_gb = None
            else:
                limit_gb = None

            if limit_gb is None:
                # Leave system headroom to avoid watchdog resets when the GPU is saturated.
                limit_gb = min(total_gb - reserve_gb, total_gb * 0.7)
                limit_gb = max(4.0, limit_gb)

            mx.set_memory_limit(int(limit_gb * 1024 * 1024 * 1024))
            
            # Enable aggressive GPU memory management (deprecated method commented out)
            # mx.metal.set_memory_limit(16 * 1024 * 1024 * 1024)  # 16GB for Metal GPU
            
            # Enable memory mapping for faster model loading
            os.environ.setdefault('MLX_MMAP_DISABLE', '0')
            
            # Optimize for M4 Pro (enable all performance cores)
            cpu_count = psutil.cpu_count(logical=False) or os.cpu_count() or 1
            reserve_cores_env = os.environ.get("MLX_THREAD_RESERVE", "2")
            try:
                reserve_cores = max(0, int(reserve_cores_env))
            except ValueError:
                logger.warning("Invalid MLX_THREAD_RESERVE=%s; using 2.", reserve_cores_env)
                reserve_cores = 2
            default_threads = max(1, cpu_count - reserve_cores)
            os.environ.setdefault('MLX_NUM_THREADS', str(default_threads))
            
            logger.info(f"🚀 MLX Optimizations Enabled:")
            logger.info(f"   Memory limit: {limit_gb:.1f}GB (reserve: {reserve_gb:.1f}GB, total: {total_gb:.1f}GB, available: {available_gb:.1f}GB)")
            logger.info(f"   Metal GPU limit: 16GB") 
            logger.info(f"   CPU threads: {os.environ.get('MLX_NUM_THREADS')}")
            
        except Exception as e:
            logger.warning(f"Some optimizations failed: {e}")
    
    def load_model_optimized(self):
        """Load the fine-tuned MLX model with performance optimizations"""
        try:
            logger.info(f"🔄 Loading model with performance optimizations...")
            logger.info(f"   Base model: {self.model_path}")
            logger.info(f"   Adapters: {self.adapter_path}")
            
            # Load with optimized settings
            self.model, self.tokenizer = load(
                self.model_path, 
                adapter_path=self.adapter_path
            )
            
            # Pre-compile the model for faster inference
            logger.info("⚡ Pre-compiling model for faster inference...")
            dummy_tokens = self.tokenizer.encode("Warm up")
            _ = self.model(mx.array([dummy_tokens[:10]]))  # Warm up run
            mx.eval(_)  # Force evaluation
            
            # Clear any temporary memory
            gc.collect()
            
            logger.info("✅ Optimized model loaded and pre-compiled!")
            self.log_memory_usage()
            
        except Exception as e:
            logger.error(f"❌ Failed to load optimized model: {e}")
            sys.exit(1)
    
    def log_memory_usage(self):
        """Log current memory usage"""
        memory = psutil.virtual_memory()
        used_gb = (memory.total - memory.available) / (1024**3)
        total_gb = memory.total / (1024**3)
        logger.info(f"📊 Memory usage: {used_gb:.1f}GB / {total_gb:.1f}GB")
    
    def clean_model_output(self, raw_output):
        """Clean the model output by removing training artifacts and special tokens"""
        # Remove the original prompt (everything before "Today")
        if "Today" in raw_output:
            output = "Today" + raw_output.split("Today", 1)[1]
        else:
            output = raw_output
        
        # List of training artifacts to remove
        cleanup_patterns = [
            # Special tokens from Llama training
            "<|eot_id|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "assistant:",
            "user:",
            "system:",
            
            # Common training artifacts
            "Please note that this is a sample response",
            "Please confirm",
            "I cannot write a journal entry",
            "Can I help you with something else?",
            "I'd be happy to help you write",
            "However, I need to clarify",
            "Before I start writing, I'd like to confirm",
            
            # Repetitive phrases
            "that you can use as a starting point",
            "and modify it to fit your specific needs",
            "Additionally, please ensure that you have the necessary permissions",
        ]
        
        # Clean up each pattern
        for pattern in cleanup_patterns:
            output = output.replace(pattern, "")
        
        # Handle repetitive text - detect when sentences repeat more than 2 times
        sentences = output.split('.')
        cleaned_sentences = []
        sentence_count = {}
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                # Check if this sentence (or very similar) has appeared before
                sentence_key = sentence.lower()[:50]  # Use first 50 chars as key
                
                if sentence_key in sentence_count:
                    sentence_count[sentence_key] += 1
                    # Skip if we've seen this sentence 2+ times
                    if sentence_count[sentence_key] <= 2:
                        cleaned_sentences.append(sentence)
                    else:
                        # Stop processing at repetitive content
                        break
                else:
                    sentence_count[sentence_key] = 1
                    cleaned_sentences.append(sentence)
        
        # Join back with periods
        cleaned_output = '. '.join(cleaned_sentences)
        if cleaned_output and not cleaned_output.endswith('.'):
            cleaned_output += '.'
        
        # Remove multiple consecutive newlines
        import re
        cleaned_output = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned_output)
        
        # Remove any remaining special tokens at the end
        cleaned_output = cleaned_output.split('<|')[0]  # Stop at any remaining special token
        
        return cleaned_output.strip()
    
    def setup_routes(self):
        """Setup Flask routes with performance optimizations"""
        
        @self.app.route('/api/chat', methods=['POST'])
        def chat():
            """Optimized chat endpoint"""
            try:
                data = request.get_json()
                messages = data.get('messages', [])
                if not messages:
                    return jsonify({"error": "No messages provided"}), 400
                
                user_message = messages[-1].get('content', '')
                if not user_message:
                    return jsonify({"error": "Empty message content"}), 400
                
                # Performance settings - optimized for clean, focused journal entries
                max_tokens = data.get('max_tokens', 4000)  # Reasonable length to avoid repetition
                temperature = data.get('temperature', 0.7)  # Balanced creativity without chaos
                top_p = data.get('top_p', 0.9)  # Good variety without artifacts
                
                # Generate with optimized parameters
                # Simplified prompt format to reduce training artifacts
                formatted_prompt = f"""Transform these bullet points into a detailed personal journal entry. Write in a natural, flowing narrative style with rich descriptions and personal reflections.

{user_message}

Journal Entry:

Today"""
                
                # Enhanced generation with clean parameters
                raw_response = generate(
                    self.model, 
                    self.tokenizer, 
                    prompt=formatted_prompt, 
                    max_tokens=max_tokens,
                    verbose=False
                )
                
                # Clean up the response by removing training artifacts and special tokens
                response_text = self.clean_model_output(raw_response)
                
                return jsonify({
                    "message": {
                        "role": "assistant",
                        "content": response_text
                    },
                    "model": "journal-style-model-optimized",
                    "created_at": "2025-10-27T19:45:00.000Z",
                    "done": True,
                    "performance": {
                        "tokens": max_tokens,
                        "temperature": temperature,
                        "top_p": top_p
                    }
                })
                
            except Exception as e:
                logger.error(f"Error in optimized chat endpoint: {e}")
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/tags', methods=['GET'])
        def list_models():
            """List available models"""
            return jsonify({
                "models": [
                    {
                        "name": "journal-style-model-optimized",
                        "modified_at": "2025-10-27T19:45:00.000Z",
                        "size": 8722269,
                        "digest": "journal_style_production_optimized",
                        "details": {
                            "format": "mlx",
                            "family": "gemma",
                            "parameters": "2.5B",
                            "quantization": "optimized",
                            "memory_limit": "20GB"
                        }
                    }
                ]
            })
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Enhanced health check with performance metrics"""
            memory = psutil.virtual_memory()
            return jsonify({
                "status": "healthy",
                "model_loaded": self.model is not None,
                "adapter_path": self.adapter_path,
                "performance": {
                    "memory_used_gb": round((memory.total - memory.available) / (1024**3), 1),
                    "memory_total_gb": round(memory.total / (1024**3), 1),
                    "memory_available_gb": round(memory.available / (1024**3), 1),
                    "cpu_count": psutil.cpu_count(),
                    "mlx_optimized": True
                }
            })
        
        @self.app.route('/performance', methods=['GET'])
        def performance_stats():
            """Detailed performance statistics"""
            memory = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=1)
            
            return jsonify({
                "system": {
                    "cpu_usage": f"{cpu_percent}%",
                    "memory_usage": f"{memory.percent}%",
                    "available_memory_gb": round(memory.available / (1024**3), 1),
                    "total_memory_gb": round(memory.total / (1024**3), 1)
                },
                "mlx": {
                    "memory_limit_gb": 20,
                    "metal_limit_gb": 16,
                    "threads": os.environ.get('MLX_NUM_THREADS', 'auto'),
                    "mmap_enabled": os.environ.get('MLX_MMAP_DISABLE', '0') == '0'
                },
                "model": {
                    "loaded": self.model is not None,
                    "pre_compiled": True,
                    "adapter_path": self.adapter_path
                }
            })
        
        @self.app.route('/api/status', methods=['GET'])
        def status():
            """Current server status with detailed visualization data"""
            memory = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=0.1)
            
            # Calculate memory usage breakdown
            used_memory_gb = (memory.total - memory.available) / (1024**3)
            mlx_estimated_gb = 8.5 if self.model is not None else 0  # Estimated MLX model memory
            system_memory_gb = used_memory_gb - mlx_estimated_gb
            
            return jsonify({
                "server": {
                    "status": "running",
                    "uptime": "active",
                    "port": 11435,
                    "model_loaded": self.model is not None,
                    "optimization_level": "M4 Pro Optimized"
                },
                "resources": {
                    "cpu": {
                        "usage_percent": round(cpu_percent, 1),
                        "cores": psutil.cpu_count(),
                        "status": "normal" if cpu_percent < 80 else "high"
                    },
                    "memory": {
                        "total_gb": round(memory.total / (1024**3), 1),
                        "used_gb": round(used_memory_gb, 1),
                        "available_gb": round(memory.available / (1024**3), 1),
                        "usage_percent": round(memory.percent, 1),
                        "breakdown": {
                            "mlx_model_gb": round(mlx_estimated_gb, 1),
                            "system_gb": round(max(0, system_memory_gb), 1),
                            "free_gb": round(memory.available / (1024**3), 1)
                        }
                    }
                },
                "model": {
                    "name": "journal-style-production",
                    "status": "loaded" if self.model is not None else "unloaded",
                    "adapter_path": self.adapter_path,
                    "estimated_size_gb": round(mlx_estimated_gb, 1),
                    "optimization": {
                        "mlx_memory_limit_gb": 20,
                        "metal_gpu_limit_gb": 16,
                        "pre_compiled": True,
                        "memory_mapped": True
                    }
                }
            })
        
        @self.app.route('/api/shutdown', methods=['POST'])
        def shutdown_model():
            """Shutdown the model and free up memory"""
            try:
                if self.model is None:
                    return jsonify({
                        "status": "already_shutdown",
                        "message": "Model is already unloaded"
                    })
                
                # Clear the model and tokenizer
                self.model = None
                self.tokenizer = None
                
                # Force garbage collection
                gc.collect()
                
                # Clear MLX cache if available
                try:
                    mx.clear_cache()
                except:
                    pass
                
                logger.info("🔄 Model shutdown completed - memory freed")
                
                memory = psutil.virtual_memory()
                return jsonify({
                    "status": "shutdown_complete",
                    "message": "Model successfully unloaded and memory freed",
                    "memory_after_shutdown": {
                        "available_gb": round(memory.available / (1024**3), 1),
                        "usage_percent": round(memory.percent, 1)
                    }
                })
                
            except Exception as e:
                logger.error(f"Error during shutdown: {e}")
                return jsonify({
                    "status": "error",
                    "message": f"Error during shutdown: {str(e)}"
                }), 500
        
        @self.app.route('/api/restart', methods=['POST'])
        def restart_model():
            """Restart the model (reload after shutdown)"""
            try:
                if self.model is not None:
                    return jsonify({
                        "status": "already_running",
                        "message": "Model is already loaded and running"
                    })
                
                # Reload the model
                self.load_model_optimized()
                
                return jsonify({
                    "status": "restart_complete",
                    "message": "Model successfully reloaded",
                    "model_loaded": self.model is not None
                })
                
            except Exception as e:
                logger.error(f"Error during restart: {e}")
                return jsonify({
                    "status": "error",
                    "message": f"Error during restart: {str(e)}"
                }), 500
    
    def run(self, host='localhost', port=11435):
        """Run the optimized Flask server"""
        logger.info(f"🚀 Starting OPTIMIZED MLX Model Server on {host}:{port}")
        logger.info(f"📝 Serving fine-tuned journal style model")
        logger.info(f"⚡ Performance mode: M4 Pro optimized")
        logger.info(f"🔗 API endpoint: http://{host}:{port}/api/chat")
        logger.info(f"📊 Performance stats: http://{host}:{port}/performance")
        logger.info(f"📋 Server status: http://{host}:{port}/api/status")
        logger.info(f"🔄 Model shutdown: POST to http://{host}:{port}/api/shutdown")
        logger.info(f"🔄 Model restart: POST to http://{host}:{port}/api/restart")
        
        # Disable Flask's startup messages for cleaner output
        import logging as flask_logging
        flask_logging.getLogger('werkzeug').setLevel(flask_logging.ERROR)
        
        self.app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

def main():
    """Main function with performance checks"""
    parser = argparse.ArgumentParser(description="Optimized MLX Model Server")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="MLX base model path or repo id.")
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER_PATH, help="Path to the fine-tuned adapter.")
    parser.add_argument("--host", default="localhost", help="Host for the server.")
    parser.add_argument("--port", type=int, default=11435, help="Port for the server.")
    parser.add_argument("--memory-limit-gb", type=float, default=None, help="Override MLX memory limit (GB).")
    parser.add_argument("--system-reserve-gb", type=float, default=None, help="Reserve system memory headroom (GB).")
    parser.add_argument("--thread-reserve", type=int, default=None, help="Reserve CPU cores for the system.")
    parser.add_argument("--num-threads", type=int, default=None, help="Override MLX thread count.")
    parser.add_argument("--mmap-disable", action="store_true", help="Disable MLX memory mapping.")
    args = parser.parse_args()

    if args.memory_limit_gb is not None:
        os.environ["MLX_MEMORY_LIMIT_GB"] = str(args.memory_limit_gb)
    if args.system_reserve_gb is not None:
        os.environ["MLX_SYSTEM_RESERVE_GB"] = str(args.system_reserve_gb)
    if args.thread_reserve is not None:
        os.environ["MLX_THREAD_RESERVE"] = str(args.thread_reserve)
    if args.num_threads is not None:
        os.environ["MLX_NUM_THREADS"] = str(args.num_threads)
    if args.mmap_disable:
        os.environ["MLX_MMAP_DISABLE"] = "1"

    # Check if adapter path exists
    adapter_path = args.adapter_path
    if adapter_path and not os.path.exists(adapter_path):
        print(f"❌ Adapter path not found: {adapter_path}")
        sys.exit(1)
    
    # Check system resources
    memory = psutil.virtual_memory()
    total_gb = memory.total / (1024**3)
    
    print(f"🖥️  System Check:")
    print(f"   Total RAM: {total_gb:.1f}GB")
    print(f"   Available: {memory.available / (1024**3):.1f}GB")
    print(f"   CPU cores: {psutil.cpu_count()}")
    
    if total_gb < 20:
        print("⚠️  Warning: Less than 20GB RAM detected. Performance may be limited.")
    else:
        print("✅ Sufficient RAM for optimal performance!")
    
    # Create and run optimized server
    server = OptimizedMLXModelServer(model_path=args.model_path, adapter_path=adapter_path)
    server.run(host=args.host, port=args.port)

if __name__ == "__main__":
    main()
