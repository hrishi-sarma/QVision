import os
import json
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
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
    MODEL_PATH = "checkpoints/best_unet_mobilenetv2.pth"
    OUTPUT_DIR = "outputs"
    
    # Model
    ENCODER = 'mobilenet_v2'
    NUM_CLASSES = 5  # beam, corrosion, major, minor, scale
    
    # Inference
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 4
    IMG_SIZE = 512
    CONFIDENCE_THRESHOLD = 0.5
    
    # Categories
    CATEGORIES = {
        0: 'beam',
        1: 'corrosion',
        2: 'major',
        3: 'minor',
        4: 'scale'
    }
    
    # Colors for visualization (BGR format for OpenCV)
    COLORS = {
        0: (255, 0, 0),      # Blue for beam
        1: (0, 255, 255),    # Yellow for corrosion
        2: (0, 0, 255),      # Red for major
        3: (0, 165, 255),    # Orange for minor
        4: (255, 0, 255)     # Magenta for scale
    }


# ============================
# Dataset Class for Testing
# ============================
class CrackTestDataset(Dataset):
    def __init__(self, images_info, annotations, img_dir, transform=None, img_size=512):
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
        
        # Create ground truth mask
        gt_mask = np.zeros((img_height, img_width, Config.NUM_CLASSES), dtype=np.uint8)
        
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
            transformed = self.transform(image=image, mask=gt_mask)
            image = transformed['image']
            gt_mask = transformed['mask']
        
        # Convert mask to tensor format (C, H, W)
        gt_mask = gt_mask.permute(2, 0, 1).float()
        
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
# Metrics
# ============================
def calculate_metrics(pred, target, threshold=0.5):
    """Calculate IoU and Dice for each class"""
    pred = (pred > threshold).float()
    
    metrics = {}
    for i in range(pred.shape[0]):  # For each class
        pred_class = pred[i]
        target_class = target[i]
        
        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum() - intersection
        
        # IoU
        iou = (intersection + 1e-6) / (union + 1e-6)
        
        # Dice
        dice = (2 * intersection + 1e-6) / (pred_class.sum() + target_class.sum() + 1e-6)
        
        metrics[f'class_{i}_iou'] = iou.item()
        metrics[f'class_{i}_dice'] = dice.item()
    
    # Overall metrics
    metrics['mean_iou'] = np.mean([metrics[f'class_{i}_iou'] for i in range(pred.shape[0])])
    metrics['mean_dice'] = np.mean([metrics[f'class_{i}_dice'] for i in range(pred.shape[0])])
    
    return metrics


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
            # Create colored mask
            colored_mask = np.zeros_like(image)
            colored_mask[class_mask > 0] = color
            # Blend with original image
            overlay = cv2.addWeighted(overlay, 1, colored_mask, alpha, 0)
    
    return overlay


def save_predictions(original_image, gt_mask, pred_mask, filename, output_dir):
    """Save comparison of ground truth and predictions"""
    # Resize masks back to original image size
    h, w = original_image.shape[:2]
    
    gt_mask_resized = np.zeros((h, w, Config.NUM_CLASSES))
    pred_mask_resized = np.zeros((h, w, Config.NUM_CLASSES))
    
    for i in range(Config.NUM_CLASSES):
        gt_mask_resized[:, :, i] = cv2.resize(gt_mask[:, :, i], (w, h), interpolation=cv2.INTER_NEAREST)
        pred_mask_resized[:, :, i] = cv2.resize(pred_mask[:, :, i], (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Create overlays
    gt_overlay = create_overlay(original_image, gt_mask_resized, Config.COLORS, alpha=0.5)
    pred_overlay = create_overlay(original_image, pred_mask_resized, Config.COLORS, alpha=0.5)
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Ground truth
    axes[1].imshow(cv2.cvtColor(gt_overlay, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Prediction
    axes[2].imshow(cv2.cvtColor(pred_overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title('Prediction', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Add legend
    legend_elements = [mpatches.Patch(facecolor=np.array(Config.COLORS[i][::-1])/255, 
                                     label=Config.CATEGORIES[i].capitalize()) 
                      for i in range(Config.NUM_CLASSES)]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)
    
    # Save figure
    base_name = os.path.splitext(filename)[0]
    save_path = os.path.join(output_dir, f'{base_name}_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save individual masks
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_original.jpg'), original_image)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_gt_overlay.jpg'), gt_overlay)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_pred_overlay.jpg'), pred_overlay)


# ============================
# Custom Collate Function
# ============================
def custom_collate_fn(batch):
    """Custom collate function to handle variable-sized original images"""
    images = torch.stack([item[0] for item in batch])
    gt_masks = torch.stack([item[1] for item in batch])
    original_images = [item[2] for item in batch]  # Keep as list
    original_sizes = [item[3] for item in batch]   # Keep as list
    filenames = [item[4] for item in batch]        # Keep as list
    
    return images, gt_masks, original_images, original_sizes, filenames


# ============================
# Testing Function
# ============================
def test_model(model, dataloader, device, output_dir):
    model.eval()
    
    all_metrics = []
    class_metrics = {i: {'iou': [], 'dice': []} for i in range(Config.NUM_CLASSES)}
    
    print("\nRunning inference on test set...\n")
    
    with torch.no_grad():
        for images, gt_masks, original_images, original_sizes, filenames in tqdm(dataloader, desc='Testing'):
            images = images.to(device)
            gt_masks = gt_masks.to(device)
            
            # Get predictions
            outputs = model(images)
            predictions = torch.sigmoid(outputs)
            
            # Process each image in batch
            for i in range(images.shape[0]):
                pred = predictions[i].cpu().numpy()
                gt = gt_masks[i].cpu().numpy()
                
                # Calculate metrics
                metrics = calculate_metrics(
                    torch.from_numpy(pred), 
                    torch.from_numpy(gt), 
                    threshold=Config.CONFIDENCE_THRESHOLD
                )
                all_metrics.append(metrics)
                
                # Store class-wise metrics
                for class_id in range(Config.NUM_CLASSES):
                    class_metrics[class_id]['iou'].append(metrics[f'class_{class_id}_iou'])
                    class_metrics[class_id]['dice'].append(metrics[f'class_{class_id}_dice'])
                
                # Prepare masks for visualization
                pred_binary = (pred > Config.CONFIDENCE_THRESHOLD).astype(np.uint8)
                pred_mask = np.transpose(pred_binary, (1, 2, 0))  # (H, W, C)
                gt_mask = np.transpose(gt, (1, 2, 0))  # (H, W, C)
                
                # Get original image (already numpy array)
                original_img = original_images[i]
                
                # Save visualizations
                save_predictions(
                    original_img, 
                    gt_mask, 
                    pred_mask, 
                    filenames[i], 
                    output_dir
                )
    
    return all_metrics, class_metrics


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
        print("Please train the model first using the training script.")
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
    test_dataset = CrackTestDataset(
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
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    # Load model
    print("\nLoading trained model...")
    model = smp.Unet(
        encoder_name=Config.ENCODER,
        encoder_weights=None,  # We'll load our trained weights
        in_channels=3,
        classes=Config.NUM_CLASSES,
        activation=None
    )
    
    # Load checkpoint
    checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(Config.DEVICE)
    
    print(f"Model loaded from epoch {checkpoint['epoch'] + 1}")
    print(f"Model's validation Dice score: {checkpoint['val_dice']:.4f}")
    print(f"Model's validation IoU score: {checkpoint['val_iou']:.4f}")
    
    # Run testing
    all_metrics, class_metrics = test_model(model, test_loader, Config.DEVICE, Config.OUTPUT_DIR)
    
    # Calculate and display overall metrics
    print("\n" + "="*80)
    print("TEST RESULTS")
    print("="*80)
    
    mean_iou = np.mean([m['mean_iou'] for m in all_metrics])
    mean_dice = np.mean([m['mean_dice'] for m in all_metrics])
    
    print(f"\nOverall Metrics:")
    print(f"  Mean IoU:  {mean_iou:.4f}")
    print(f"  Mean Dice: {mean_dice:.4f}")
    
    print(f"\nClass-wise Metrics:")
    for class_id in range(Config.NUM_CLASSES):
        class_name = Config.CATEGORIES[class_id]
        avg_iou = np.mean(class_metrics[class_id]['iou'])
        avg_dice = np.mean(class_metrics[class_id]['dice'])
        print(f"  {class_name.capitalize():12s} - IoU: {avg_iou:.4f}, Dice: {avg_dice:.4f}")
    
    # Save metrics to file
    results_file = os.path.join(Config.OUTPUT_DIR, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TEST RESULTS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {Config.MODEL_PATH}\n")
        f.write(f"Test images: {len(images_info)}\n")
        f.write(f"Confidence threshold: {Config.CONFIDENCE_THRESHOLD}\n\n")
        f.write(f"Overall Metrics:\n")
        f.write(f"  Mean IoU:  {mean_iou:.4f}\n")
        f.write(f"  Mean Dice: {mean_dice:.4f}\n\n")
        f.write(f"Class-wise Metrics:\n")
        for class_id in range(Config.NUM_CLASSES):
            class_name = Config.CATEGORIES[class_id]
            avg_iou = np.mean(class_metrics[class_id]['iou'])
            avg_dice = np.mean(class_metrics[class_id]['dice'])
            f.write(f"  {class_name.capitalize():12s} - IoU: {avg_iou:.4f}, Dice: {avg_dice:.4f}\n")
    
    print(f"\nResults saved to: {results_file}")
    print(f"Output images saved to: {Config.OUTPUT_DIR}/")
    print("\nTesting completed successfully!")


if __name__ == "__main__":
    main()