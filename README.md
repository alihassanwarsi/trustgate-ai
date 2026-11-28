# TrustGate AI

Local prompt-injection detection application powered by a fine-tuned and quantized `Qwen2.5-0.5B-Instruct` GGUF model (`Q4_K_M` / `Q8_0`).

## Overview

TrustGate AI screens untrusted text inputs (user prompts, retrieved documents, or tool outputs) offline and classifies them as `SAFE` or `INJECTION` without relying on external LLM APIs.

## Stack

- **Inference:** `llama-cpp-python` (local CPU, GGUF)
- **Backend:** FastAPI + Pydantic
- **Interface:** Gradio

## Project Status

Initial repository setup. Usage instructions, API documentation, and benchmark results will be added as components are implemented.