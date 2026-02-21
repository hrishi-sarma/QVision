import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import segmentation_models_pytorch as smp
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
warnings.filterwarnings('ignore')


# ============================
# Configuration
# ============================
class Config:
    # Paths
    DATA_ROOT = "CrackVision12K/split_dataset_final"
    TRAIN_IMG_DIR = "CrackVision12K/split_dataset_final/train/IMG"
    TRAIN_GT_DIR = "CrackVision12K/split_dataset_final/train/GT"
    VAL_IMG_DIR = "CrackVision12K/split_dataset_final/val/IMG"
    VAL_GT_DIR = "CrackVision12K/split_dataset_final/val/GT"
    
    # Model
    ENCODER = 'mobilenet_v2'
    ENCODER_WEIGHTS = 'imagenet'
    NUM_CLASSES = 4  # background, minor, major, corrosion (derived from crack width/intensity)
    
    # Training
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 24
    NUM_EPOCHS = 30  # Reduced for faster training
    LEARNING_RATE = 0.001
    IMG_SIZE = 320  # Smaller for speed
    
    # Checkpoints
    CHECKPOINT_DIR = "checkpoints"
    BEST_MODEL_PATH = "checkpoints/best_crackvision_model.pth"
    
    # Training optimizations
    USE_AMP = True
    NUM_WORKERS = 6
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 8
    
    # Crack classification thresholds (based on crack intensity/width in GT)
    MINOR_THRESHOLD = 100  # Pixel intensity threshold
    MAJOR_THRESHOLD = 200
    
    # Class weights
    CLASS_WEIGHTS = torch.tensor([0.5, 2.0, 4.0, 3.0])  # background, minor, major, corrosion


# ============================
# Dataset Class
# ============================
class CrackVision12KDataset(Dataset):
    def __init__(self, img_dir, gt_dir, transform=None, img_size=320):
        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get all image files
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        print(f"Found {len(self.img_files)} images in {img_dir}")
    
    def __len__(self):
        return len(self.img_files)
    
    def classify_crack_type(self, crack_mask):
        """
        Classify cracks into categories based on intensity/width
        - Minor: thin cracks (low intensity)
        - Major: thick cracks (high intensity)
        - Corrosion: medium cracks with specific patterns
        """
        # Create multi-class mask (H, W, 4) -> [background, minor, major, corrosion]
        h, w = crack_mask.shape
        multi_mask = np.zeros((h, w, Config.NUM_CLASSES), dtype=np.uint8)
        
        if crack_mask.max() == 0:
            # No cracks - all background
            multi_mask[:, :, 0] = 1
            return multi_mask
        
        # Normalize crack mask to 0-255
        crack_norm = (crack_mask > 0).astype(np.uint8) * 255
        
        # Calculate crack width using morphological operations
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(crack_norm, kernel, iterations=2)
        eroded = cv2.erode(crack_norm, kernel, iterations=1)
        width_map = dilated - eroded
        
        # Classify based on crack characteristics
        # Minor cracks: thin lines
        minor_mask = (crack_norm > 0) & (width_map < Config.MINOR_THRESHOLD)
        
        # Major cracks: thick lines
        major_mask = (crack_norm > 0) & (width_map >= Config.MAJOR_THRESHOLD)
        
        # Corrosion: medium width with specific texture
        corrosion_mask = (crack_norm > 0) & (width_map >= Config.MINOR_THRESHOLD) & (width_map < Config.MAJOR_THRESHOLD)
        
        # If crack is too small, classify as minor
        if crack_norm.sum() < 100:
            minor_mask = crack_norm > 0
            major_mask = np.zeros_like(crack_norm, dtype=bool)
            corrosion_mask = np.zeros_like(crack_norm, dtype=bool)
        
        # Assign to channels
        multi_mask[:, :, 0] = (~(minor_mask | major_mask | corrosion_mask)).astype(np.uint8)  # background
        multi_mask[:, :, 1] = minor_mask.astype(np.uint8)  # minor
        multi_mask[:, :, 2] = major_mask.astype(np.uint8)  # major
        multi_mask[:, :, 3] = corrosion_mask.astype(np.uint8)  # corrosion
        
        return multi_mask
    
    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        
        # Load image
        img_path = os.path.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load ground truth mask
        # Try both .png and .jpg extensions for GT
        gt_name = os.path.splitext(img_name)[0] + '.png'
        gt_path = os.path.join(self.gt_dir, gt_name)
        if not os.path.exists(gt_path):
            gt_name = os.path.splitext(img_name)[0] + '.jpg'
            gt_path = os.path.join(self.gt_dir, gt_name)
        
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        
        # Classify cracks into categories
        multi_mask = self.classify_crack_type(gt_mask)
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image, mask=multi_mask)
            image = transformed['image']
            multi_mask = transformed['mask']
        
        # Convert mask to tensor format (C, H, W)
        multi_mask = multi_mask.permute(2, 0, 1).float()
        
        return image, multi_mask


# ============================
# Transforms
# ============================
def get_train_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
            A.RandomGamma(gamma_limit=(85, 115), p=1),
        ], p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 30.0), p=1),
            A.GaussianBlur(blur_limit=3, p=1),
        ], p=0.3),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])

def get_val_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


# ============================
# Loss Function
# ============================
class WeightedFocalDiceLoss(nn.Module):
    def __init__(self, class_weights, alpha=0.25, gamma=2.0):
        super().__init__()
        self.class_weights = class_weights.to(Config.DEVICE)
        self.alpha = alpha
        self.gamma = gamma
    
    def focal_loss(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        # Apply class weights
        weighted_loss = focal_loss * self.class_weights.view(1, -1, 1, 1)
        return weighted_loss.mean()
    
    def dice_loss(self, inputs, targets, smooth=1e-6):
        inputs = torch.sigmoid(inputs)
        
        intersection = (inputs * targets).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()
    
    def forward(self, pred, target):
        focal = self.focal_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return focal + dice


# ============================
# Metrics
# ============================
def calculate_metrics(pred, target, threshold=0.5):
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    
    dice = (2. * intersection + 1e-6) / (union + 1e-6)
    iou = (intersection + 1e-6) / (union - intersection + 1e-6)
    
    return dice.mean(), iou.mean()


def calculate_class_metrics(pred, target, num_classes=4):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    
    class_dice = []
    class_iou = []
    
    for i in range(num_classes):
        pred_class = pred[:, i, :, :]
        target_class = target[:, i, :, :]
        
        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum()
        
        dice = (2. * intersection + 1e-6) / (union + 1e-6)
        iou = (intersection + 1e-6) / (union - intersection + 1e-6)
        
        class_dice.append(dice.item())
        class_iou.append(iou.item())
    
    return class_dice, class_iou


# ============================
# Training Functions
# ============================
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Train]')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        with autocast(enabled=Config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        
        with torch.no_grad():
            dice, iou = calculate_metrics(outputs, masks)
            running_dice += dice.item()
            running_iou += iou.item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{dice.item():.4f}',
            'iou': f'{iou.item():.4f}'
        })
    
    return running_loss / len(dataloader), running_dice / len(dataloader), running_iou / len(dataloader)


def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    
    epoch_class_dice = [0.0] * Config.NUM_CLASSES
    epoch_class_iou = [0.0] * Config.NUM_CLASSES
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Val]')
    with torch.no_grad():
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            with autocast(enabled=Config.USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            
            dice, iou = calculate_metrics(outputs, masks)
            running_dice += dice.item()
            running_iou += iou.item()
            
            class_dice, class_iou = calculate_class_metrics(outputs, masks)
            for i in range(Config.NUM_CLASSES):
                epoch_class_dice[i] += class_dice[i]
                epoch_class_iou[i] += class_iou[i]
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice.item():.4f}',
                'iou': f'{iou.item():.4f}'
            })
    
    n = len(dataloader)
    return (running_loss / n, running_dice / n, running_iou / n,
            [d / n for d in epoch_class_dice], [i / n for i in epoch_class_iou])


# ============================
# Main Training Pipeline
# ============================
def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    
    print(f"Device: {Config.DEVICE}")
    print(f"Mixed Precision: {Config.USE_AMP}")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Image Size: {Config.IMG_SIZE}\n")
    
    # Create datasets
    train_dataset = CrackVision12KDataset(
        Config.TRAIN_IMG_DIR,
        Config.TRAIN_GT_DIR,
        transform=get_train_transforms(Config.IMG_SIZE),
        img_size=Config.IMG_SIZE
    )
    
    val_dataset = CrackVision12KDataset(
        Config.VAL_IMG_DIR,
        Config.VAL_GT_DIR,
        transform=get_val_transforms(Config.IMG_SIZE),
        img_size=Config.IMG_SIZE
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )
    
    # Create model
    print("Initializing U-Net with MobileNetV2...")
    model = smp.Unet(
        encoder_name=Config.ENCODER,
        encoder_weights=Config.ENCODER_WEIGHTS,
        in_channels=3,
        classes=Config.NUM_CLASSES,
        activation=None
    )
    model = model.to(Config.DEVICE)
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
    
    # Loss, optimizer, scheduler
    criterion = WeightedFocalDiceLoss(class_weights=Config.CLASS_WEIGHTS)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS, eta_min=1e-6)
    scaler = GradScaler()
    
    best_val_dice = 0.0
    patience_counter = 0
    
    print("Starting training...\n")
    print("=" * 100)
    
    class_names = ['Background', 'Minor', 'Major', 'Corrosion']
    
    for epoch in range(Config.NUM_EPOCHS):
        train_loss, train_dice, train_iou = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, Config.DEVICE, epoch
        )
        
        val_loss, val_dice, val_iou, val_class_dice, val_class_iou = validate(
            model, val_loader, criterion, Config.DEVICE, epoch
        )
        
        scheduler.step()
        
        print(f"\nEpoch {epoch+1}/{Config.NUM_EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Train - Loss: {train_loss:.4f}, Dice: {train_dice:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}")
        
        print("\nValidation Class Metrics:")
        for i, name in enumerate(class_names):
            print(f"  {name:12s} - Dice: {val_class_dice[i]:.4f}, IoU: {val_class_iou[i]:.4f}")
        
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'val_iou': val_iou,
                'val_class_dice': val_class_dice,
                'val_class_iou': val_class_iou,
            }, Config.BEST_MODEL_PATH)
            print(f"✓ Best model saved! Dice: {val_dice:.4f}")
        else:
            patience_counter += 1
        
        if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        print("=" * 100)
    
    print(f"\nTraining completed! Best Dice: {best_val_dice:.4f}")
    print(f"Model saved: {Config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()