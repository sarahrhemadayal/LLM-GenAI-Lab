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
    # Load DenseNet121 pretrained on ImageNet
    # We use weights=models.DenseNet121_Weights.DEFAULT instead of pretrained=True to avoid deprecation warnings
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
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

if __name__ == "__main__":
    model = load_densenet()
    # Dummy image tensor check
    dummy_img = torch.randn(1, 3, 224, 224)
    findings = get_top_findings(model, dummy_img)
    print("Test CNN Inference Output:", findings)
