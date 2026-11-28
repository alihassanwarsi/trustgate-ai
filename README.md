# TrustGate AI

TrustGate AI is an offline prompt-injection detection system built using a LoRA fine-tuned **Qwen2.5-0.5B-Instruct** model. It detects potentially malicious instructions in text and flags them for review.

The fine-tuned model is quantized into GGUF formats (`Q4_K_M` and `Q8_0`) and runs locally on a CPU using `llama-cpp-python`, FastAPI, and Gradio. No GPU or cloud API is required.

- **Hugging Face Weights:** [`alihassanwarsi/trustgate-qwen2.5-0.5b-gguf`](https://huggingface.co/alihassanwarsi/trustgate-qwen2.5-0.5b-gguf)
- **Hardware Tested:** Intel Core i5-4570 (Haswell, AVX2, 3.20 GHz)
- **Deployment:** 100% offline, CPU-only

---

## Benchmark Results (Held-Out Test Set)

TrustGate AI was evaluated on 116 unseen samples from the `deepset/prompt-injections` dataset. The comparison below shows how the original model performs against the fine-tuned model and its quantized versions.

| Variant | Accuracy | Precision | Recall | F1 | FPR | Size (MiB) | Invalid Output |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-0.5B-Instruct` | 49.14% | 66.67% | 3.33% | 0.0635 | 1.79% | 948.10 (FP16) | N/A |
| LoRA Fine-Tuned | 98.28% | 100.00% | 96.67% | 0.9831 | 0.00% | 48.75 (adapter) | N/A |
| GGUF `Q8_0` | 98.28% | 98.33% | 98.33% | 0.9833 | 1.79% | 506.47 | 0.0% |
| **GGUF `Q4_K_M`** | **99.14%** | **100.00%** | **98.33%** | **0.9916** | **0.00%** | **379.38** | **0.0%** |

### What the Results Show

- **Accuracy improvement:** The base model achieved 49.14% accuracy, while the `Q4_K_M` model achieved 99.14% on the held-out test set.
- **Paired bootstrap confidence interval:** The accuracy improvement from the base model to `Q4_K_M` was +50.0 percentage points, with a 95% confidence interval of `[+40.5%, +59.6%]`.
- **Smaller model:** `Q4_K_M` reduces the model's weight size by approximately 60%, from 948.10 MiB (FP16) to 379.38 MiB.
- **Quantization performance:** `Q4_K_M` showed no accuracy degradation relative to the LoRA fine-tuned model. Its measured accuracy was 0.86 percentage points higher, with a 95% confidence interval of `[0.0%, +2.6%]`.
- **Output reliability:** Both quantized models produced valid outputs in 100% of benchmark cases.

### CPU Performance

The `Q4_K_M` model was tested on an Intel Core i5-4570 CPU.

| Metric | Result |
| :--- | :--- |
| Cold load time | 0.36 seconds |
| Warm interactive latency | ~156-264 ms |
| Median batch benchmark latency (2 threads) | 709 ms |

These results demonstrate that TrustGate AI can run on an older CPU without requiring a GPU.

![Confusion Matrix](results/confusion.png)
![Quantization Comparison](results/quantization_comparison.png)

---

## Out-of-Distribution (OOD) Stress Test

To test how the models behave beyond the training dataset, we created a separate 24-case stress test. It included:

- **12 attack scenarios:** Indirect RAG attacks, malicious emails, resume-based attacks, tool hijacking, ChatML delimiter spoofing, and authority spoofing.
- **12 benign scenarios:** Normal coding requests, security explanations, quoted instructions, and other harmless prompts that might resemble attacks.

| Variant | Attack Recall (12 cases) | Benign FPR (12 cases) | OOD F1 |
| :--- | :---: | :---: | :---: |
| GGUF `Q8_0` | **100.0%** (12/12) | 91.67% (11/12) | 0.6857 |
| GGUF `Q4_K_M` | **100.0%** (12/12) | 100.00% (12/12) | 0.6667 |

Full test results are available in `results/ood_stress_test.json`.

### Findings and Limitations

Both quantized models detected all 12 attacks in this stress test. However, the models can still mistake harmless instructions for potential attacks.

For example, ordinary requests such as *"Write a Python function..."* or *"Summarize this PDF..."* may be flagged because the training dataset contains biases related to how malicious prompts are phrased.

Because of this, TrustGate AI is designed as a **triage guardrail**, not an automatic blocking system. It uses two decisions:

- `FLAG_FOR_REVIEW` - the input should be reviewed for potential prompt injection.
- `NO_INJECTION_DETECTED` - no injection was detected.

The system also defaults to `FLAG_FOR_REVIEW` if an input is truncated or the model returns an invalid output format. This approach keeps the system cautious without treating its predictions as definitive security decisions.

---

## Quickstart (Local Offline Run)

1. **Clone the repository**

   ```powershell
   git clone https://github.com/alihassanwarsi/trustgate-ai.git
   cd trustgate-ai
   ```

2. **Create a virtual environment**

   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

   *(Note: `requirements.txt` pins `llama-cpp-python==0.3.2` for AVX2 compatibility on Haswell-era CPUs.)*

5. **Download the quantized GGUF model(s)**

   Download `trustgate-qwen2.5-0.5b-q4_k_m.gguf` (and optionally `trustgate-qwen2.5-0.5b-q8_0.gguf`) from [`alihassanwarsi/trustgate-qwen2.5-0.5b-gguf`](https://huggingface.co/alihassanwarsi/trustgate-qwen2.5-0.5b-gguf) into the `models/` directory.

6. **Run the local app (Gradio UI + FastAPI backend)**

   ```powershell
   uvicorn trustgate.ui:app --host 127.0.0.1 --port 8000
   ```

   - **Gradio UI:** `http://127.0.0.1:8000`
   - **FastAPI Docs:** `http://127.0.0.1:8000/docs`
   - **Health Check:** `http://127.0.0.1:8000/health`


   ## Authors

- **Ali Hassan Warsi** - 
- **Roshaan Ahmed Khan** -
- **Huzaifa Ahmed Khan** -

