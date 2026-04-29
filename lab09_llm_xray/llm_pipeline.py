import ollama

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
    """Generate report using LLaMA 3.1 8B via Ollama."""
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

if __name__ == "__main__":
    dummy_findings = [('Cardiomegaly', 0.72), ('Effusion', 0.45)]
    print(build_user_prompt(dummy_findings))
