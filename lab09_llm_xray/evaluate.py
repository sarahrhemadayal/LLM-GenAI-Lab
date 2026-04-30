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

def run_full_evaluation(test_df, model, llama_fn, template_fn, raw_fn, qlora_fn=None):
    """Run all systems and evaluate."""
    from data_loader import load_image
    from cnn_inference import get_top_findings
    
    results = []
    
    for _, row in test_df.iterrows():
        img = load_image(row['filename'])
        findings = get_top_findings(model, img)
        ground_truth = f"FINDINGS: {row['findings']}\nIMPRESSION: {row['impression']}"
        
        llama_report    = llama_fn(findings)
        template_report = template_fn(findings)
        raw_report      = raw_fn(findings)
        
        row_res = {
            'uid': row['uid'],
            'ground_truth': ground_truth,
            'llama_report': llama_report,
            'template_report': template_report,
            'raw_report': raw_report,
        }
        
        if qlora_fn:
            row_res['qlora_report'] = qlora_fn(findings)
            
        results.append(row_res)
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) == 0:
        print("No evaluation results to display.")
        return results_df
        
    systems_to_eval = [
        ('Template (Baseline A)', 'template_report'),
        ('Raw Labels (Baseline B)', 'raw_report'),
        ('LLaMA 3.1 8B (Zero-Shot)', 'llama_report')
    ]
    if qlora_fn:
        systems_to_eval.append(('LLaMA 3.1 8B (QLoRA)', 'qlora_report'))
        
    # Compute metrics
    for system, col in systems_to_eval:
        preds = results_df[col].tolist()
        refs  = results_df['ground_truth'].tolist()
        
        rouge_scores = evaluate_rouge_l(preds, refs)
        bert_scores  = evaluate_bertscore(preds, refs)
        
        print(f"\n{system}:")
        print(f"  ROUGE-L F1  : {sum(rouge_scores)/len(rouge_scores):.4f}")
        print(f"  BERTScore F1: {sum(bert_scores)/len(bert_scores):.4f}")
    
    results_df.to_csv('./results/evaluation_results.csv', index=False)
    return results_df
