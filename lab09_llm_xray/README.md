# LLM-Based Radiology Report Generation

This project implements a framework for generating clinical radiology reports from chest X-ray images. Inspired by the **LLaMA-XR** framework, it extracts disease findings using a pretrained DenseNet-121 Convolutional Neural Network (CNN) and feeds those structured findings into a Meta LLaMA 3.1 8B model via zero-shot prompting to generate the final clinical report.

The output reports are evaluated against two baselines (template-based and raw CNN tags) using ROUGE-L and BERTScore on the Indiana University Chest X-rays dataset.

---

## 🛠 Target Hardware Specifications

While this pipeline can be executed in various environments, it has been specifically optimized and tested for the following ML Server environment:

| Component | Specification |
| :--- | :--- |
| **CPU** | Intel Xeon Processor (2 × 16 cores = 32 cores), 2.1 GHz |
| **GPU** | NVIDIA Tesla V100 |
| **GPU Memory**| 32 GB |
| **RAM** | High performance system RAM |
| **Storage** | 36 TB (12 TB × 3 HDD) |

**Why this matters**: The Meta LLaMA 3.1 8B model requires at least 8-16 GB of VRAM to comfortably run in 4-bit/8-bit quantization. The Tesla V100 (32GB) allows it to run smoothly with significant headroom.

---

## 🚀 Setup Instructions

### 1. General Setup (Any Environment)

**Prerequisites:**
- Python 3.10+
- `pip` or `conda`
- [Kaggle API token](https://www.kaggle.com/docs/api) (`kaggle.json` placed in `~/.kaggle/`)

1. **Clone the repository / Navigate to the directory:**
   ```bash
   cd lab09_llm_xray
   ```

2. **Set up a Virtual Environment (Recommended):**
   ```bash
   conda create -n llm_xray python=3.10 -y
   conda activate llm_xray
   # OR using venv:
   python3 -m venv venv && source venv/bin/activate
   ```

3. **Install Python Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Ollama & Pull the LLaMA Model:**
   Follow instructions at [ollama.com](https://ollama.com/download) or run:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3.1:8b
   ```

5. **Download the Dataset:**
   ```bash
   mkdir -p ./data && cd ./data
   kaggle datasets download -d raddar/chest-xrays-indiana-university
   unzip -q chest-xrays-indiana-university.zip
   cd ..
   ```

### 2. Automated Setup (For the target ML Server)

If you are running this on the specified ML Server (or a Linux/macOS environment with `curl` and `unzip`), you can use the provided setup script.

Ensure your `~/.kaggle/kaggle.json` file is correctly configured before running!

```bash
cd lab09_llm_xray
chmod +x setup.sh
./setup.sh
```
This script will automatically:
- Download the IU Chest X-ray dataset from Kaggle.
- Unzip it into the `data/` directory.
- Install Ollama (if not already installed).
- Pull the `llama3.1:8b` model.

---

## 🖥 Running the Pipeline

Once your environment is set up, the data is downloaded, and the model is pulled, you can run the full evaluation pipeline.

```bash
python main.py
```

### What happens when you run `main.py`?
1. **Data Loading**: Samples 50 test image-report pairs from the IU dataset (`data_loader.py`).
2. **CNN Inference**: Passes the images through a pretrained DenseNet-121 to extract confidence scores for 14 disease classes (`cnn_inference.py`).
3. **Report Generation**: 
   - **LLaMA 3.1**: Feeds the findings into the LLM via Ollama (`llm_pipeline.py`).
   - **Baselines**: Generates control reports using simple templates and raw tags (`baselines.py`).
4. **Evaluation**: Compares the generated reports against the ground-truth medical reports using ROUGE-L and BERTScore (`evaluate.py`).
5. **Output**: Prints the final metrics to the console and saves the full comparison to `results/evaluation_results.csv`.

---

## 📁 Project Structure

```text
lab09_llm_xray/
├── baselines.py          # Baseline generation (Templates & Raw Tags)
├── cnn_inference.py      # DenseNet-121 disease extraction
├── data_loader.py        # Data sampling and PIL image transformations
├── evaluate.py           # ROUGE-L and BERTScore logic
├── llm_pipeline.py       # Ollama integration and Prompt design
├── main.py               # Main execution and evaluation runner
├── requirements.txt      # Python dependencies
├── setup.sh              # Automated setup script
├── data/                 # Directory for Kaggle dataset
└── results/              # Directory for evaluation outputs
```

## ⚠️ Limitations

- **CNN Weights**: This pipeline currently uses standard ImageNet weights for the DenseNet-121. In a production setting, weights fine-tuned on medical images (like CheXNet from NIH ChestX-ray14) would be required for medically accurate findings.
- **Zero-Shot Prompting**: We utilize zero-shot prompting rather than QLoRA fine-tuning for simplicity. Performance metrics may be slightly lower than deeply fine-tuned architectures.
- **Hallucinations**: Generative LLMs can hallucinate clinical details. The outputs of this project should never be used for real medical diagnoses.
