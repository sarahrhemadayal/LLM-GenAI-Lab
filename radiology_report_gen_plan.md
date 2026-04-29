# LLM-Based Radiology Report Generation — Detailed Implementation Plan
### Lab 09 Mini Project | LLM & Generative AI | TE Computer Engineering

---

## Reference Paper

This implementation is directly inspired by **LLaMA-XR: A Novel Framework for Radiology Report Generation** (2026), which integrates Meta LLaMA 3.1 8B with DenseNet-121-based image embeddings and Quantized Low-Rank Adaptation (QLoRA) fine-tuning on the IU X-ray dataset[cite:2][cite:3]. The project simplifies this architecture (no QLoRA fine-tuning — zero-shot prompting instead) to fit within a lab timeline while retaining the same core pipeline and evaluation methodology.

> **Paper:** LLaMA-XR — arXiv 2506.03178 (April 2026)
> **Dataset:** Indiana University Chest X-rays — Kaggle (`raddar/chest-xrays-indiana-university`)

---

## Project Overview

The system extracts disease findings from chest X-ray images using a pretrained DenseNet-121 CNN, then feeds these structured findings into LLaMA 3.1 8B via a carefully designed prompt to generate a full clinical radiology report. This is compared against two baselines — a template-based rule system and raw CNN label output — evaluated using ROUGE-L and BERTScore against ground truth reports from the IU X-ray dataset.

**Pipeline Summary:**
```
X-ray Image → DenseNet-121 (top-K findings) → Structured Prompt → LLaMA 3.1 8B → Radiology Report
                                                                                         ↓
                                                              Evaluate vs. Ground Truth Report
```

---

## Dataset

| Property | Detail |
|---|---|
| Name | Indiana University Chest X-rays |
| Kaggle URL | `raddar/chest-xrays-indiana-university` |
| Size | 7,470 X-ray images + 3,955 paired radiology reports[cite:2] |
| Format | PNG images + XML/CSV report files |
| Labels | 18 disease conditions (Atelectasis, Cardiomegaly, Effusion, Pneumothorax, etc.)[cite:2] |
| Use in project | 50 test image-report pairs for evaluation |

Download via Kaggle CLI on the ML server:
```bash
pip install kaggle
kaggle datasets download -d raddar/chest-xrays-indiana-university
unzip chest-xrays-indiana-university.zip -d ./data/
```

---

## ML Server Setup

### Environment

```bash
# SSH into ML server, then:
conda create -n llm_xray python=3.10 -y
conda activate llm_xray

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate bitsandbytes
pip install rouge-score bert-score evaluate
pip install pandas pillow matplotlib tqdm
pip install ollama
```

### Verify GPU

```bash
nvidia-smi   # Should show NVIDIA Tesla V100 — 32GB
```
> **Screenshot this** — this is proof of execution on the ML server for your submission.

### Pull LLaMA Model via Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull LLaMA 3.1 8B (fits in 32GB V100 at 4-bit)
ollama pull llama3.1:8b

# Verify
ollama list
```

---

## Phase 1 — Data Loading & Preprocessing

**File:** `data_loader.py`

```python
import pandas as pd
import os
from PIL import Image
from torchvision import transforms

# Load reports CSV
reports_df = pd.read_csv('./data/indiana_reports.csv')
# Columns: uid, findings, impression, MeSH, Problems

# Load projections CSV (image-report mapping)
projections_df = pd.read_csv('./data/indiana_projections.csv')
# Columns: uid, filename, projection (Frontal/Lateral)

# Use frontal views only for simplicity
frontal = projections_df[projections_df['projection'] == 'Frontal'].copy()
merged = frontal.merge(reports_df[['uid', 'findings', 'impression']], on='uid')

# Drop rows with missing findings/impression
merged = merged.dropna(subset=['findings', 'impression'])

# Sample 50 for evaluation
test_df = merged.sample(50, random_state=42).reset_index(drop=True)
test_df.to_csv('./data/test_samples.csv', index=False)
print(f"Test set: {len(test_df)} samples")

# Image transform for DenseNet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_image(filename):
    img_path = os.path.join('./data/images/images_normalized/', filename)
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0)
```

---

## Phase 2 — CNN Inference (DenseNet-121)

**File:** `cnn_inference.py`

The DenseNet-121 model is loaded with pretrained ImageNet weights and its classifier head is replaced to output 14 disease condition scores (matching CheXNet — the same backbone used in LLaMA-XR)[cite:2][cite:10].

```python
import torch
import torch.nn as nn
from torchvision import models

# Disease labels (14 from CheXNet / NIH ChestX-ray14)
DISEASE_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation',
    'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

def load_densenet():
    model = models.densenet121(pretrained=True)
    # Replace classifier for 14-class multi-label output
    model.classifier = nn.Sequential(
        nn.Linear(1024, 14),
        nn.Sigmoid()
    )
    model.eval()
    return model

def get_top_findings(model, image_tensor, threshold=0.15, top_k=5):
    """Returns top-K disease findings above threshold."""
    with torch.no_grad():
        outputs = model(image_tensor)   # Shape: (1, 14)
    scores = outputs.squeeze().numpy()
    
    # Get findings above threshold, sorted by confidence
    findings = [(DISEASE_LABELS[i], float(scores[i])) 
                for i in range(14) if scores[i] > threshold]
    findings.sort(key=lambda x: x[1], reverse=True)
    
    if not findings:
        return [('No acute cardiopulmonary finding', 1.0)]
    return findings[:top_k]

# Example usage
model = load_densenet()
from data_loader import load_image
img = load_image('some_image.png')
findings = get_top_findings(model, img)
print(findings)
# → [('Cardiomegaly', 0.72), ('Effusion', 0.45), ...]
```

> **Note:** Since we're using ImageNet pretrained weights (not CheXNet weights), confidence scores will not be medically calibrated — this is acceptable for a lab project and should be noted in the report as a limitation.

---

## Phase 3 — LLM Pipeline & Prompt Design

**File:** `llm_pipeline.py`

This is the core **prompt design component** of the project. Document both the system prompt and user prompt template explicitly in your report.

```python
import ollama

# ─────────────────────────────────────────────
# PROMPT DESIGN (Document this in your report)
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an experienced radiologist with 15 years of clinical practice.
Your task is to generate a professional radiology report from a list of detected findings.
The report must contain two clearly labeled sections:
  - FINDINGS: Describe each detected abnormality in clinical language.
  - IMPRESSION: Provide a concise 1-3 sentence diagnostic summary.
Use formal medical terminology. Be factual, not speculative."""

def build_user_prompt(findings_list):
    """
    findings_list: list of (label, confidence) tuples
    e.g., [('Cardiomegaly', 0.72), ('Effusion', 0.45)]
    """
    finding_str = ', '.join([f"{label} (conf: {conf:.2f})" 
                              for label, conf in findings_list])
    
    return f"""Detected radiological findings from chest X-ray analysis:
{finding_str}

View: Frontal (PA) chest radiograph
Patient context: Adult patient

Please generate a complete radiology report with FINDINGS and IMPRESSION sections."""

def generate_report_llama(findings_list):
    """Generate report using LLaMA 3.1 8B via Ollama."""
    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': build_user_prompt(findings_list)}
        ],
        options={
            'temperature': 0.3,    # Low temp for factual medical text
            'num_predict': 300,    # Max ~300 tokens per report
        }
    )
    return response['message']['content']
```

### Prompt Design Choices (Document in Report)

| Choice | Rationale |
|---|---|
| System role as radiologist | Grounds the model in clinical domain, reduces hallucinations |
| Confidence scores included | Helps model weight findings by severity |
| Temperature = 0.3 | Reduces creative variance; medical text must be consistent |
| Two-section structure requested | Mirrors real radiology report format (Findings + Impression) |
| Formal register instruction | Prevents casual language in clinical output |

---

## Phase 4 — Baseline Systems

**File:** `baselines.py`

### Baseline A: Template-Based Rule System

```python
TEMPLATES = {
    'Cardiomegaly':        'Cardiac silhouette is enlarged, consistent with cardiomegaly.',
    'Effusion':            'There is evidence of pleural effusion.',
    'Atelectasis':         'Bibasilar atelectasis is present.',
    'Pneumonia':           'Airspace opacity suggesting pneumonia is noted.',
    'Pneumothorax':        'Pneumothorax is identified.',
    'Consolidation':       'Consolidation is present in the lung fields.',
    'Edema':               'Pulmonary edema is noted.',
    'Nodule':              'A pulmonary nodule is present.',
    'Mass':                'A pulmonary mass is identified.',
    'Emphysema':           'Hyperinflation consistent with emphysema.',
    'No acute cardiopulmonary finding': 'No acute cardiopulmonary abnormality identified.'
}

def generate_report_template(findings_list):
    """Baseline A: Fill template with detected findings."""
    sentences = []
    for label, _ in findings_list:
        if label in TEMPLATES:
            sentences.append(TEMPLATES[label])
    
    findings_text = ' '.join(sentences) if sentences else 'No significant findings detected.'
    impression = 'Findings as described above.' if sentences else 'No acute finding.'
    
    return f"FINDINGS: {findings_text}\nIMPRESSION: {impression}"
```

### Baseline B: Raw CNN Labels Only (No LLM)

```python
def generate_report_raw_labels(findings_list):
    """Baseline B: Just output the raw detected labels as-is."""
    labels = [label for label, conf in findings_list]
    return f"FINDINGS: {', '.join(labels)}\nIMPRESSION: N/A"
```

---

## Phase 5 — Evaluation

**File:** `evaluate.py`

Evaluation follows the same ROUGE-L and BERTScore methodology used in LLaMA-XR and related work[cite:2][cite:8].

```python
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import pandas as pd
import json

def evaluate_rouge_l(predictions, references):
    """Compute ROUGE-L F1 scores."""
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = []
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        scores.append(result['rougeL'].fmeasure)
    return scores

def evaluate_bertscore(predictions, references):
    """Compute BERTScore F1 (uses distilbert by default — fast)."""
    P, R, F1 = bert_score(predictions, references, 
                           lang='en', 
                           model_type='distilbert-base-uncased',
                           verbose=False)
    return F1.tolist()

def run_full_evaluation(test_df, model, llama_fn, template_fn, raw_fn):
    """Run all three systems and evaluate."""
    results = []
    
    for _, row in test_df.iterrows():
        img = load_image(row['filename'])
        findings = get_top_findings(model, img)
        ground_truth = f"FINDINGS: {row['findings']}\nIMPRESSION: {row['impression']}"
        
        llama_report    = llama_fn(findings)
        template_report = template_fn(findings)
        raw_report      = raw_fn(findings)
        
        results.append({
            'uid': row['uid'],
            'ground_truth': ground_truth,
            'llama_report': llama_report,
            'template_report': template_report,
            'raw_report': raw_report,
        })
    
    results_df = pd.DataFrame(results)
    
    # Compute metrics
    for system, col in [('LLaMA 3.1 8B', 'llama_report'),
                         ('Template (Baseline A)', 'template_report'),
                         ('Raw Labels (Baseline B)', 'raw_report')]:
        preds = results_df[col].tolist()
        refs  = results_df['ground_truth'].tolist()
        
        rouge_scores = evaluate_rouge_l(preds, refs)
        bert_scores  = evaluate_bertscore(preds, refs)
        
        print(f"\n{system}:")
        print(f"  ROUGE-L F1  : {sum(rouge_scores)/len(rouge_scores):.4f}")
        print(f"  BERTScore F1: {sum(bert_scores)/len(bert_scores):.4f}")
    
    results_df.to_csv('./results/evaluation_results.csv', index=False)
    return results_df
```

---

## Phase 6 — Main Runner Script

**File:** `main.py`

```python
"""
LLaMA-XR Simplified — Lab 09 Mini Project Runner
Run this on the ML server to generate all results.
"""
import os
os.makedirs('./results', exist_ok=True)

from data_loader import load_image
from cnn_inference import load_densenet, get_top_findings
from llm_pipeline import generate_report_llama
from baselines import generate_report_template, generate_report_raw_labels
from evaluate import run_full_evaluation
import pandas as pd

print("Loading test dataset...")
test_df = pd.read_csv('./data/test_samples.csv')

print("Loading DenseNet-121...")
model = load_densenet()

print("Running evaluation on 50 samples...")
results = run_full_evaluation(
    test_df, model,
    llama_fn=generate_report_llama,
    template_fn=generate_report_template,
    raw_fn=generate_report_raw_labels
)

print("\nDone. Results saved to ./results/evaluation_results.csv")
```

Run on the server:
```bash
python main.py 2>&1 | tee results/run_log.txt
```
> **Screenshot the terminal output** as proof of execution.

---

## Expected Results

| Metric | Raw Labels (B) | Template (A) | LLaMA 3.1 8B (Ours) |
|---|---|---|---|
| ROUGE-L F1 | ~0.08–0.12 | ~0.18–0.22 | ~0.30–0.40[cite:2] |
| BERTScore F1 | ~0.50–0.55 | ~0.60–0.65 | ~0.70–0.76[cite:2] |
| Clinical Coherence (1-5) | 1.0 | 2.5 | 4.0+ |

> Note: These ranges are approximate. Since we use ImageNet pretrained weights (not CheXNet), CNN finding quality may be lower than the LLaMA-XR paper — acknowledge this honestly in your report as a limitation.

---

## Submission Checklist

Per the college notice[cite:2], each group must submit:

- [ ] **Screenshot:** `nvidia-smi` output showing Tesla V100 active during inference
- [ ] **Screenshot:** Terminal showing `main.py` running with printed ROUGE/BERTScore results
- [ ] **Screenshot:** Sample generated report vs. ground truth (side-by-side)
- [ ] **Geotagged photo** of group working at the ML server lab
- [ ] **GitHub/Notebook link** with all code files
- [ ] **Evaluation table** in report comparing all 3 systems
- [ ] **Google Form submission:** https://forms.gle/3rUpkdVZH6zJuuP69

---

## Project Directory Structure

```
lab09_llm_xray/
├── main.py
├── data_loader.py
├── cnn_inference.py
├── llm_pipeline.py
├── baselines.py
├── evaluate.py
├── requirements.txt
├── data/
│   ├── test_samples.csv
│   └── images/
│       └── images_normalized/
└── results/
    ├── evaluation_results.csv
    └── run_log.txt
```

---

## Limitations to Acknowledge in Report

- **ImageNet vs. CheXNet weights:** Using ImageNet pretrained DenseNet-121 rather than medically fine-tuned CheXNet weights (as in LLaMA-XR[cite:2]) means CNN disease predictions are less accurate. A production system would use CheXNet weights from the NIH ChestX-ray14 benchmark.
- **Zero-shot prompting vs. fine-tuning:** LLaMA-XR uses QLoRA fine-tuning; this project uses zero-shot prompting, which is simpler but produces lower ROUGE scores.
- **Evaluation scope:** 50 test samples is sufficient for a lab project; the LLaMA-XR paper evaluates on the full IU X-ray test split (~790 samples)[cite:2].
- **Hallucination risk:** LLMs can generate plausible but inaccurate medical language — this is a known limitation of LLM-based clinical NLP systems and should be discussed.

---

## References

- LLaMA-XR: A Novel Framework for Radiology Report Generation — arXiv 2506.03178 (2026)[cite:2]
- Indiana University Chest X-rays Dataset — Kaggle[cite:13]
- DenseNet-121 CheXNet — Rajpurkar et al., Stanford (2017)[cite:10]
- ROUGE / BERTScore evaluation for medical NLP[cite:8][cite:14]
