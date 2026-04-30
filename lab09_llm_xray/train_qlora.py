import os
import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset
import pandas as pd
from cnn_inference import load_densenet, get_top_findings
from data_loader import load_image, load_and_prepare_data
from llm_pipeline import SYSTEM_PROMPT
from tqdm import tqdm

def format_instruction(findings_str, impression, findings_label):
    # Same user prompt structure as in llm_pipeline.py
    user_prompt = f"""Detected radiological findings from chest X-ray analysis:
{findings_str}

View: Frontal (PA) chest radiograph
Patient context: Adult patient

Please generate a complete radiology report with FINDINGS and IMPRESSION sections."""

    report = f"FINDINGS: {findings_label}\nIMPRESSION: {impression}"
    
    # We use LLaMA 3 instruct chat template implicitly or explicitly
    # For simplicity, we structure it as System, User, Assistant text block
    text = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{report}<|eot_id|>"
    return text

def prepare_dataset(df, cnn_model):
    print("Preparing dataset with CNN findings...")
    formatted_data = []
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img = load_image(row['filename'])
        findings = get_top_findings(cnn_model, img)
        finding_str = ', '.join([f"{label} (conf: {conf:.2f})" for label, conf in findings])
        text = format_instruction(finding_str, row['impression'], row['findings'])
        formatted_data.append({"text": text})
        
    return Dataset.from_list(formatted_data)

def main():
    model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    # Note: Requires huggingface-cli login with appropriate token
    
    print("Loading data...")
    train_df, _ = load_and_prepare_data()
    
    # For time efficiency in lab, limit to 500 samples if desired, or use full
    # train_df = train_df.sample(500, random_state=42)
    
    cnn_model = load_densenet()
    dataset = prepare_dataset(train_df, cnn_model)
    
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    training_args = TrainingArguments(
        output_dir="./results/qlora_checkpoints",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        max_steps=200, # Set to a fixed number for the lab, or use num_train_epochs=1
        save_steps=50,
        fp16=True,
        optim="paged_adamw_8bit"
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,
        args=training_args,
    )
    
    print("Starting training...")
    trainer.train()
    
    output_dir = "./results/qlora_adapter"
    print(f"Saving adapter to {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    main()
