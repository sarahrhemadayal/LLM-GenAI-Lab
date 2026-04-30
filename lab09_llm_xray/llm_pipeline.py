import ollama
import torch

# ─────────────────────────────────────────────
# PROMPT DESIGN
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
    """Generate report using LLaMA 3.1 8B via Ollama (Zero-Shot)."""
    try:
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
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return "FINDINGS: API Error\nIMPRESSION: API Error"

# ─────────────────────────────────────────────
# QLORA INFERENCE
# ─────────────────────────────────────────────

def load_qlora_model(adapter_path="./results/qlora_adapter", base_model_name="meta-llama/Meta-Llama-3.1-8B-Instruct"):
    """Loads the base model in 4-bit and applies the trained LoRA adapter."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    import os
    
    if not os.path.exists(adapter_path):
        print(f"Adapter not found at {adapter_path}. Please run train_qlora.py first.")
        return None, None
        
    print("Loading base model in 4-bit and applying QLoRA adapter...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    
    return model, tokenizer

def generate_report_qlora(findings_list, model, tokenizer):
    """Generate report using the fine-tuned QLoRA model."""
    if model is None or tokenizer is None:
        return "FINDINGS: Model Not Loaded\nIMPRESSION: Model Not Loaded"
        
    user_prompt = build_user_prompt(findings_list)
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
    
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs, 
            max_new_tokens=300, 
            temperature=0.3, 
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Extract only the generated assistant response
    response_ids = outputs[0][inputs.shape[-1]:]
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response

if __name__ == "__main__":
    dummy_findings = [('Cardiomegaly', 0.72), ('Effusion', 0.45)]
    print(build_user_prompt(dummy_findings))
