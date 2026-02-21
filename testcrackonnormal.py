import os
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ============================
# Configuration
# ============================
class Config:
    # Paths
    TEST_DIR = "TEST/images"
    TEST_ANNOTATION_FILE = "TEST/trainval.json"
    MODEL_PATH = "checkpoints/best_crackvision_model.pth"
    OUTPUT_DIR = "outputs_crackvision"
    
    # Model
    ENCODER = 'mobilenet_v2'
    NUM_CLASSES = 4  # background, minor, major, corrosion
    
    # Inference
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 4
    IMG_SIZE = 320
    CONFIDENCE_THRESHOLD = 0.5
    
    # Categories (mapping from new model classes)
    CATEGORIES = {
        0: 'background',
        1: 'minor',
        2: 'major',
        3: 'corrosion'
    }
    
    # Original dataset categories (for ground truth)
    ORIGINAL_CATEGORIES = {
        0: 'beam',
        1: 'corrosion',
        2: 'major',
        3: 'minor',
        4: 'scale'
    }
    
    # Colors for visualization (BGR format)
    COLORS = {
        0: (128, 128, 128),  # Gray for background
        1: (0, 165, 255),    # Orange for minor
        2: (0, 0, 255),      # Red for major
        3: (0, 255, 255)     # Yellow for corrosion
    }
    
    # Original colors for GT
    GT_COLORS = {
        0: (255, 0, 0),      # Blue for beam
        1: (0, 255, 255),    # Yellow for corrosion
        2: (0, 0, 255),      # Red for major
        3: (0, 165, 255),    # Orange for minor
        4: (255, 0, 255)     # Magenta for scale
    }


# ============================
# Dataset Class for Testing
# ============================
class OriginalTestDataset(Dataset):
    def __init__(self, images_info, annotations, img_dir, transform=None, img_size=320):
        self.images_info = images_info
        self.annotations = annotations
        self.img_dir = img_dir
        self.transform = transform
        self.img_size = img_size
        
        # Create image_id to annotations mapping
        self.img_to_anns = {}
        for ann in annotations:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)
    
    def __len__(self):
        return len(self.images_info)
    
    def __getitem__(self, idx):
        img_info = self.images_info[idx]
        img_id = img_info['id']
        img_filename = img_info['file_name']
        img_height = img_info['height']
        img_width = img_info['width']
        
        # Load image
        img_path = os.path.join(self.img_dir, img_filename)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_image = image.copy()
        
        # Create ground truth mask (5 classes from original dataset)
        gt_mask = np.zeros((img_height, img_width, 5), dtype=np.uint8)
        
        # Get annotations for this image
        if img_id in self.img_to_anns:
            for ann in self.img_to_anns[img_id]:
                category_id = ann['category_id']
                segmentation = ann['segmentation']
                
                for seg in segmentation:
                    poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                    temp_mask = gt_mask[:, :, category_id].copy()
                    cv2.fillPoly(temp_mask, [poly], 1)
                    gt_mask[:, :, category_id] = temp_mask
        
        # Store original size
        original_size = (img_height, img_width)
        
        # Apply transformations
        if self.transform:
            # We don't transform the GT mask since we'll compare with predictions
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, gt_mask, original_image, original_size, img_filename


# ============================
# Transforms
# ============================
def get_test_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


# ============================
# Custom Collate Function
# ============================
def custom_collate_fn(batch):
    """Custom collate function to handle variable-sized original images"""
    images = torch.stack([item[0] for item in batch])
    gt_masks = [item[1] for item in batch]  # Keep as list (different sizes)
    original_images = [item[2] for item in batch]
    original_sizes = [item[3] for item in batch]
    filenames = [item[4] for item in batch]
    
    return images, gt_masks, original_images, original_sizes, filenames


# ============================
# Visualization Functions
# ============================
def create_overlay(image, mask, colors, alpha=0.5):
    """Create an overlay of masks on the original image"""
    overlay = image.copy()
    
    for class_id in range(mask.shape[2]):
        class_mask = mask[:, :, class_id]
        if class_mask.max() > 0:
            color = colors[class_id]
            colored_mask = np.zeros_like(image)
            colored_mask[class_mask > 0] = color
            overlay = cv2.addWeighted(overlay, 1, colored_mask, alpha, 0)
    
    return overlay


def save_predictions(original_image, gt_mask, pred_mask, filename, output_dir, stats):
    """Save comparison of ground truth and predictions"""
    h, w = original_image.shape[:2]
    
    # Resize prediction mask back to original size
    pred_mask_resized = np.zeros((h, w, Config.NUM_CLASSES))
    for i in range(Config.NUM_CLASSES):
        pred_mask_resized[:, :, i] = cv2.resize(
            pred_mask[:, :, i], (w, h), interpolation=cv2.INTER_NEAREST
        )
    
    # Create overlays
    gt_overlay = create_overlay(original_image, gt_mask, Config.GT_COLORS, alpha=0.5)
    pred_overlay = create_overlay(original_image, pred_mask_resized, Config.COLORS, alpha=0.5)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Ground truth
    axes[1].imshow(cv2.cvtColor(gt_overlay, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Ground Truth (Original Labels)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Prediction
    axes[2].imshow(cv2.cvtColor(pred_overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f'Prediction (New Model)\n{stats}', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Add legends
    gt_legend = [mpatches.Patch(facecolor=np.array(Config.GT_COLORS[i][::-1])/255, 
                                 label=Config.ORIGINAL_CATEGORIES[i].capitalize()) 
                for i in range(5)]
    
    pred_legend = [mpatches.Patch(facecolor=np.array(Config.COLORS[i][::-1])/255, 
                                   label=Config.CATEGORIES[i].capitalize()) 
                  for i in range(Config.NUM_CLASSES)]
    
    fig.legend(handles=gt_legend, loc='lower left', ncol=5, fontsize=10, title='GT Categories')
    fig.legend(handles=pred_legend, loc='lower right', ncol=4, fontsize=10, title='Predicted Categories')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    
    # Save
    base_name = os.path.splitext(filename)[0]
    save_path = os.path.join(output_dir, f'{base_name}_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save individual outputs
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_original.jpg'), original_image)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_gt_overlay.jpg'), gt_overlay)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_pred_overlay.jpg'), pred_overlay)


# ============================
# Testing Function
# ============================
def test_model(model, dataloader, device, output_dir):
    model.eval()
    
    all_predictions = []
    detection_stats = {
        'total_images': 0,
        'images_with_cracks_detected': 0,
        'minor_detected': 0,
        'major_detected': 0,
        'corrosion_detected': 0,
    }
    
    print("\nRunning inference on test set...\n")
    
    with torch.no_grad():
        for images, gt_masks, original_images, original_sizes, filenames in tqdm(dataloader, desc='Testing'):
            images = images.to(device)
            
            # Get predictions
            outputs = model(images)
            predictions = torch.sigmoid(outputs)
            
            # Process each image in batch
            for i in range(images.shape[0]):
                pred = predictions[i].cpu().numpy()
                gt = gt_masks[i]
                
                # Convert predictions to binary masks
                pred_binary = (pred > Config.CONFIDENCE_THRESHOLD).astype(np.uint8)
                pred_mask = np.transpose(pred_binary, (1, 2, 0))  # (H, W, C)
                
                # Get original image
                original_img = original_images[i]
                
                # Calculate detection stats
                detection_stats['total_images'] += 1
                has_cracks = False
                
                if pred_mask[:, :, 1].sum() > 0:  # Minor
                    detection_stats['minor_detected'] += 1
                    has_cracks = True
                
                if pred_mask[:, :, 2].sum() > 0:  # Major
                    detection_stats['major_detected'] += 1
                    has_cracks = True
                
                if pred_mask[:, :, 3].sum() > 0:  # Corrosion
                    detection_stats['corrosion_detected'] += 1
                    has_cracks = True
                
                if has_cracks:
                    detection_stats['images_with_cracks_detected'] += 1
                
                # Create stats string for image
                stats_str = f"Minor: {'✓' if pred_mask[:, :, 1].sum() > 0 else '✗'} | "
                stats_str += f"Major: {'✓' if pred_mask[:, :, 2].sum() > 0 else '✗'} | "
                stats_str += f"Corr: {'✓' if pred_mask[:, :, 3].sum() > 0 else '✗'}"
                
                # Save visualizations
                save_predictions(
                    original_img, 
                    gt, 
                    pred_mask, 
                    filenames[i], 
                    output_dir,
                    stats_str
                )
    
    return detection_stats


# ============================
# Main Testing Pipeline
# ============================
def main():
    print(f"Using device: {Config.DEVICE}")
    
    # Create output directory
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    # Check if model exists
    if not os.path.exists(Config.MODEL_PATH):
        print(f"Error: Model not found at {Config.MODEL_PATH}")
        print("Please train the model first using train_crackvision.py")
        return
    
    # Load test annotations
    print("Loading test annotations...")
    with open(Config.TEST_ANNOTATION_FILE, 'r') as f:
        test_data = json.load(f)
    
    images_info = test_data['images']
    annotations = test_data['annotations']
    
    print(f"Total test images: {len(images_info)}")
    print(f"Total test annotations: {len(annotations)}")
    
    # Create test dataset
    test_dataset = OriginalTestDataset(
        images_info,
        annotations,
        Config.TEST_DIR,
        transform=get_test_transforms(Config.IMG_SIZE),
        img_size=Config.IMG_SIZE
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    # Load model
    print("\nLoading trained model...")
    model = smp.Unet(
        encoder_name=Config.ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=Config.NUM_CLASSES,
        activation=None
    )
    
    # Load checkpoint
    checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(Config.DEVICE)
    
    print(f"Model loaded from epoch {checkpoint['epoch'] + 1}")
    if 'val_dice' in checkpoint:
        print(f"Model's validation Dice score: {checkpoint['val_dice']:.4f}")
        print(f"Model's validation IoU score: {checkpoint['val_iou']:.4f}")
    
    # Run testing
    detection_stats = test_model(model, test_loader, Config.DEVICE, Config.OUTPUT_DIR)
    
    # Display results
    print("\n" + "="*80)
    print("TEST RESULTS - CRACK DETECTION STATISTICS")
    print("="*80)
    
    print(f"\nTotal test images: {detection_stats['total_images']}")
    print(f"Images with cracks detected: {detection_stats['images_with_cracks_detected']} "
          f"({100*detection_stats['images_with_cracks_detected']/detection_stats['total_images']:.1f}%)")
    
    print(f"\nDetection by crack type:")
    print(f"  Minor cracks:     {detection_stats['minor_detected']} images")
    print(f"  Major cracks:     {detection_stats['major_detected']} images")
    print(f"  Corrosion cracks: {detection_stats['corrosion_detected']} images")
    
    # Save results to file
    results_file = os.path.join(Config.OUTPUT_DIR, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TEST RESULTS - CRACK DETECTION STATISTICS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {Config.MODEL_PATH}\n")
        f.write(f"Test images: {len(images_info)}\n")
        f.write(f"Confidence threshold: {Config.CONFIDENCE_THRESHOLD}\n\n")
        
        f.write(f"Images with cracks detected: {detection_stats['images_with_cracks_detected']} / {detection_stats['total_images']} ")
        f.write(f"({100*detection_stats['images_with_cracks_detected']/detection_stats['total_images']:.1f}%)\n\n")
        
        f.write(f"Detection by crack type:\n")
        f.write(f"  Minor cracks:     {detection_stats['minor_detected']} images\n")
        f.write(f"  Major cracks:     {detection_stats['major_detected']} images\n")
        f.write(f"  Corrosion cracks: {detection_stats['corrosion_detected']} images\n")
        
        f.write(f"\nNote: The model was trained on CrackVision12K dataset which uses\n")
        f.write(f"automatic crack classification (minor/major/corrosion) based on\n")
        f.write(f"crack width and intensity, different from the original manual\n")
        f.write(f"annotations (beam/corrosion/major/minor/scale).\n")
    
    print(f"\nResults saved to: {results_file}")
    print(f"Output images saved to: {Config.OUTPUT_DIR}/")
    print("\nTesting completed successfully!")
    
    print("\n" + "="*80)
    print("NOTE: Ground truth shows original manual labels (5 classes).")
    print("Predictions show new model's automatic classification (4 classes).")
    print("Direct comparison metrics are not computed due to different")
    print("classification schemes, but you can visually assess crack detection.")
    print("="*80)


if __name__ == "__main__":
    main()