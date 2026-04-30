# LLM-Based Radiology Report Generation

This project implements a framework for generating clinical radiology reports from chest X-ray images. Inspired by the **LLaMA-XR** framework, it extracts disease findings using a pretrained DenseNet-121 Convolutional Neural Network (CNN) and feeds those structured findings into a Meta LLaMA 3.1 8B model. 

We implement **QLoRA (Quantized Low-Rank Adaptation)** fine-tuning to train a custom adapter for the LLaMA model, allowing it to natively learn the mapping between findings and high-quality clinical reports.

The output reports are evaluated against multiple baselines (template-based, raw CNN tags, and zero-shot LLaMA) using ROUGE-L and BERTScore on the Indiana University Chest X-rays dataset.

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

**Why this matters**: QLoRA fine-tuning for a LLaMA 3.1 8B model in 4-bit precision requires around 8-12 GB of VRAM. The Tesla V100 (32GB) provides an excellent environment with significant headroom for larger batch sizes.

---

## 🚀 Setup Instructions

### 1. General Setup (Any Environment)

**Prerequisites:**
- Python 3.10+
- `pip` or `conda`
- [Kaggle API token](https://www.kaggle.com/docs/api) (`kaggle.json` placed in `~/.kaggle/`)
- [HuggingFace Account](https://huggingface.co/) (with access granted to `meta-llama/Meta-Llama-3.1-8B-Instruct`)

1. **Clone the repository / Navigate to the directory:**
   ```bash
   cd lab09_llm_xray
   ```

2. **Set up a Virtual Environment (Recommended):**
   ```bash
   conda create -n llm_xray python=3.10 -y
   conda activate llm_xray
   ```

3. **Install Python Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Authenticate with HuggingFace:**
   Since QLoRA training uses the `transformers` library, you must log in to download the model weights:
   ```bash
   huggingface-cli login
   ```
   *Paste your access token when prompted.*

5. **Install Ollama & Pull the Model (For Zero-Shot Baseline):**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3.1:8b
   ```

6. **Download the Dataset:**
   ```bash
   mkdir -p ./data && cd ./data
   kaggle datasets download -d raddar/chest-xrays-indiana-university
   unzip -q chest-xrays-indiana-university.zip
   cd ..
   ```

### 2. Automated Setup (For the target ML Server)

If you are running this on the specified ML Server, you can use the provided setup script. **Ensure your `~/.kaggle/kaggle.json` file is correctly configured!**

```bash
cd lab09_llm_xray
chmod +x setup.sh
./setup.sh
```
*Note: You still need to run `huggingface-cli login` manually before training.*

---

## 🖥 Running the Pipeline

### Step 1: Train the QLoRA Adapter
Before evaluating, you must fine-tune the model on the training dataset mapping findings to reports.

```bash
python train_qlora.py
```
*This process extracts CNN findings for the training split, configures LLaMA 3.1 8B in 4-bit precision, and runs SFT (Supervised Fine-Tuning). The trained adapter is saved to `./results/qlora_adapter`.*

### Step 2: Run Evaluation
Once training is complete, execute the main runner to evaluate all models on the held-out test set.

```bash
python main.py
```

### What happens when you run `main.py`?
1. **Data Loading**: Loads the test split generated during the training phase (`data_loader.py`).
2. **CNN Inference**: Passes test images through a pretrained DenseNet-121 (`cnn_inference.py`).
3. **Report Generation**: 
   - **QLoRA**: Loads the trained adapter via `transformers` and generates reports natively.
   - **Zero-Shot**: Uses Ollama to prompt the base LLaMA model without fine-tuning.
   - **Baselines**: Generates control reports using simple templates and raw tags (`baselines.py`).
4. **Evaluation**: Compares the generated reports against the ground-truth medical reports using ROUGE-L and BERTScore (`evaluate.py`).
5. **Output**: Prints the final metrics to the console and saves the full comparison to `results/evaluation_results.csv`.

---

## 📁 Project Structure

```text
lab09_llm_xray/
├── baselines.py          # Baseline generation (Templates & Raw Tags)
├── cnn_inference.py      # DenseNet-121 disease extraction
├── data_loader.py        # Data sampling and split logic
├── evaluate.py           # ROUGE-L and BERTScore metric tracking
├── llm_pipeline.py       # Prompt design and HuggingFace/Ollama loading logic
├── main.py               # Main execution and evaluation runner
├── requirements.txt      # Python dependencies
├── setup.sh              # Automated data/Ollama setup script
├── train_qlora.py        # PEFT/TRL script for QLoRA fine-tuning
├── data/                 # Directory for Kaggle dataset
└── results/              # Output directory for adapters and CSV results
```

## ⚠️ Limitations

- **CNN Weights**: This pipeline currently uses standard ImageNet weights for the DenseNet-121. In a production setting, weights fine-tuned on medical images (like CheXNet from NIH ChestX-ray14) would be required for highly accurate clinical findings.
- **Hallucinations**: Generative LLMs can hallucinate clinical details. The outputs of this project should never be used for real medical diagnoses.
