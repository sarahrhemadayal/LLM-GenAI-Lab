"""
LLaMA-XR Simplified — Lab 09 Mini Project Runner
Run this on the ML server to generate all results.
"""
import os
os.makedirs('./results', exist_ok=True)

from data_loader import load_image, load_and_prepare_data
from cnn_inference import load_densenet, get_top_findings
from llm_pipeline import generate_report_llama, load_qlora_model, generate_report_qlora
from baselines import generate_report_template, generate_report_raw_labels
from evaluate import run_full_evaluation
import pandas as pd

def main():
    print("Loading/Preparing test dataset...")
    train_df, test_df = load_and_prepare_data('./data')
    
    if len(test_df) == 0:
        print("Test dataset is empty. Please run setup.sh to download the data.")
        return
        
    print("Loading DenseNet-121...")
    model = load_densenet()

    # Load QLoRA model if it exists
    qlora_model, qlora_tokenizer = load_qlora_model()
    
    if qlora_model is not None:
        print("QLoRA model successfully loaded. It will be included in the evaluation.")
        qlora_fn = lambda findings: generate_report_qlora(findings, qlora_model, qlora_tokenizer)
    else:
        print("QLoRA model not found. Evaluation will run without it (Zero-Shot + Baselines only).")
        qlora_fn = None

    print(f"Running evaluation on {len(test_df)} samples...")
    results = run_full_evaluation(
        test_df, model,
        llama_fn=generate_report_llama,
        template_fn=generate_report_template,
        raw_fn=generate_report_raw_labels,
        qlora_fn=qlora_fn
    )

    print("\nDone. Results saved to ./results/evaluation_results.csv")

if __name__ == "__main__":
    main()
