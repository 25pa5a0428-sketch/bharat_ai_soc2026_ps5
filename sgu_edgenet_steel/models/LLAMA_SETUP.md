# Offline Setup for Meta Llama-3.2-1B-Instruct

Raw weights (~2.5 GB) are excluded due to GitHub's 100 MB limit and Meta's Llama 3.2 Community License.

## Download Once for Offline Execution
1. Install CLI and authenticate: `pip install huggingface_hub && huggingface-cli login`
2. Cache weights locally: `huggingface-cli download meta-llama/Llama-3.2-1B-Instruct --cache-dir sgu_edgenet_steel/models/Llama-3.2-1B-Instruct`
3. Or point to an existing cache before running: `export LLAMA_CACHE_DIR=/path/to/Llama-3.2-1B-Instruct`
