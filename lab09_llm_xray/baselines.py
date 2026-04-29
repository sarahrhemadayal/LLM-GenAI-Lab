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

def generate_report_raw_labels(findings_list):
    """Baseline B: Just output the raw detected labels as-is."""
    labels = [label for label, conf in findings_list]
    return f"FINDINGS: {', '.join(labels)}\nIMPRESSION: N/A"

if __name__ == "__main__":
    dummy_findings = [('Cardiomegaly', 0.72), ('Effusion', 0.45)]
    print("Baseline A:\n", generate_report_template(dummy_findings))
    print("\nBaseline B:\n", generate_report_raw_labels(dummy_findings))
