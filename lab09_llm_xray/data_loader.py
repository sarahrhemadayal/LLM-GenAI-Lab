import pandas as pd
import os
from PIL import Image
from torchvision import transforms

# Load reports CSV
def load_and_prepare_data(base_path='./data'):
    reports_path = os.path.join(base_path, 'indiana_reports.csv')
    projections_path = os.path.join(base_path, 'indiana_projections.csv')
    
    if not os.path.exists(reports_path) or not os.path.exists(projections_path):
        print("Warning: CSV files not found in data directory. Please ensure you have downloaded the dataset.")
        return pd.DataFrame()
        
    reports_df = pd.read_csv(reports_path)
    # Columns: uid, findings, impression, MeSH, Problems

    # Load projections CSV (image-report mapping)
    projections_df = pd.read_csv(projections_path)
    # Columns: uid, filename, projection (Frontal/Lateral)

    # Use frontal views only for simplicity
    frontal = projections_df[projections_df['projection'] == 'Frontal'].copy()
    merged = frontal.merge(reports_df[['uid', 'findings', 'impression']], on='uid')

    # Drop rows with missing findings/impression
    merged = merged.dropna(subset=['findings', 'impression'])

    # Sample 50 for evaluation
    test_idx = merged.sample(50, random_state=42).index
    test_df = merged.loc[test_idx].reset_index(drop=True)
    train_df = merged.drop(test_idx).reset_index(drop=True)
    
    test_samples_path = os.path.join(base_path, 'test_samples.csv')
    train_samples_path = os.path.join(base_path, 'train_samples.csv')
    test_df.to_csv(test_samples_path, index=False)
    train_df.to_csv(train_samples_path, index=False)
    print(f"Test set: {len(test_df)} samples")
    print(f"Train set: {len(train_df)} samples")
    return train_df, test_df

# Image transform for DenseNet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_image(filename):
    img_path = os.path.join('./data/images/images_normalized/', filename)
    if not os.path.exists(img_path):
        print(f"Warning: Image {filename} not found at {img_path}")
        # Return a dummy tensor if not found to avoid crashing the pipeline during testing
        import torch
        return torch.randn(1, 3, 224, 224)
        
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0)

if __name__ == "__main__":
    load_and_prepare_data()
