import os
import json
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import segmentation_models_pytorch as smp
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============================
# Configuration
# ============================
class Config:
    # Paths
    TRAIN_DIR = "TRAIN/images"
    ANNOTATION_FILE = "TRAIN/trainval.json"
    
    # Model
    ENCODER = 'mobilenet_v2'
    ENCODER_WEIGHTS = 'imagenet'
    NUM_CLASSES = 5  # beam, corrosion, major, minor, scale
    ACTIVATION = None  # Will use sigmoid for multi-label or softmax for single-label
    
    # Training
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    IMG_SIZE = 512
    
    # Validation split
    VAL_SPLIT = 0.2
    RANDOM_SEED = 42
    
    # Checkpoints
    CHECKPOINT_DIR = "checkpoints"
    BEST_MODEL_PATH = "checkpoints/best_unet_mobilenetv2.pth"
    
    # Multi-label segmentation (can have multiple crack types in one image)
    MULTI_LABEL = True


# ============================
# Dataset Class
# ============================
class CrackDataset(Dataset):
    def __init__(self, images_info, annotations, img_dir, transform=None, img_size=512):
        self.images_info = images_info
        self.annotations = annotations
        self.img_dir = img_dir
        self.transform = transform
        self.img_size = img_size
        
        # Create image_id to annotations mapp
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
        
        # Create mask with multiple channels for each class
        mask = np.zeros((img_height, img_width, Config.NUM_CLASSES), dtype=np.uint8)
        
        # Get annotations for this image
        if img_id in self.img_to_anns:
            for ann in self.img_to_anns[img_id]:
                category_id = ann['category_id']
                segmentation = ann['segmentation']
                
                # Create polygon mask for this annotation
                for seg in segmentation:
                    poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                    # Create temporary 2D mask for this channel
                    temp_mask = mask[:, :, category_id].copy()
                    cv2.fillPoly(temp_mask, [poly], 1)
                    mask[:, :, category_id] = temp_mask
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Convert mask to tensor format (C, H, W)
        mask = mask.permute(2, 0, 1).float()
        
        return image, mask


# ============================
# Transforms
# ============================
def get_train_transforms(img_size):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(p=0.3),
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
# Metrics
# ============================
class DiceCoefficient:
    def __init__(self, smooth=1e-6):
        self.smooth = smooth
    
    def __call__(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return dice.mean()


class IoU:
    def __init__(self, smooth=1e-6):
        self.smooth = smooth
    
    def __call__(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return iou.mean()


# ============================
# Loss Functions
# ============================
class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_loss = smp.losses.DiceLoss(mode='multilabel')
    
    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice_loss(pred, target)
        return bce_loss + dice_loss


# ============================
# Training Functions
# ============================
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    dice_metric = DiceCoefficient()
    iou_metric = IoU()
    
    running_dice = 0.0
    running_iou = 0.0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Train]')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Calculate metrics
        with torch.no_grad():
            dice = dice_metric(outputs, masks)
            iou = iou_metric(outputs, masks)
            running_dice += dice.item()
            running_iou += iou.item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{dice.item():.4f}',
            'iou': f'{iou.item():.4f}'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_dice = running_dice / len(dataloader)
    epoch_iou = running_iou / len(dataloader)
    
    return epoch_loss, epoch_dice, epoch_iou


def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    running_loss = 0.0
    dice_metric = DiceCoefficient()
    iou_metric = IoU()
    
    running_dice = 0.0
    running_iou = 0.0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Val]')
    with torch.no_grad():
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            
            # Calculate metrics
            dice = dice_metric(outputs, masks)
            iou = iou_metric(outputs, masks)
            running_dice += dice.item()
            running_iou += iou.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice.item():.4f}',
                'iou': f'{iou.item():.4f}'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_dice = running_dice / len(dataloader)
    epoch_iou = running_iou / len(dataloader)
    
    return epoch_loss, epoch_dice, epoch_iou


# ============================
# Main Training Pipeline
# ============================
def main():
    # Set random seeds
    torch.manual_seed(Config.RANDOM_SEED)
    np.random.seed(Config.RANDOM_SEED)
    
    # Create checkpoint directory
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    
    print(f"Using device: {Config.DEVICE}")
    
    # Load COCO format annotations
    print("Loading annotations...")
    with open(Config.ANNOTATION_FILE, 'r') as f:
        coco_data = json.load(f)
    
    images_info = coco_data['images']
    annotations = coco_data['annotations']
    categories = coco_data['categories']
    
    print(f"Total images: {len(images_info)}")
    print(f"Total annotations: {len(annotations)}")
    print(f"Categories: {[cat['name'] for cat in categories]}")
    
    # Split dataset
    train_imgs, val_imgs = train_test_split(
        images_info, 
        test_size=Config.VAL_SPLIT, 
        random_state=Config.RANDOM_SEED
    )
    
    print(f"Training images: {len(train_imgs)}")
    print(f"Validation images: {len(val_imgs)}")
    
    # Create datasets
    train_dataset = CrackDataset(
        train_imgs, 
        annotations, 
        Config.TRAIN_DIR,
        transform=get_train_transforms(Config.IMG_SIZE),
        img_size=Config.IMG_SIZE
    )
    
    val_dataset = CrackDataset(
        val_imgs, 
        annotations, 
        Config.TRAIN_DIR,
        transform=get_val_transforms(Config.IMG_SIZE),
        img_size=Config.IMG_SIZE
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model - UNet with MobileNetV2 encoder
    print("\nInitializing U-Net with MobileNetV2 encoder...")
    model = smp.Unet(
        encoder_name=Config.ENCODER,
        encoder_weights=Config.ENCODER_WEIGHTS,
        in_channels=3,
        classes=Config.NUM_CLASSES,
        activation=Config.ACTIVATION
    )
    model = model.to(Config.DEVICE)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    best_val_dice = 0.0
    
    print("\nStarting training...\n")
    for epoch in range(Config.NUM_EPOCHS):
        train_loss, train_dice, train_iou = train_one_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE, epoch
        )
        
        val_loss, val_dice, val_iou = validate(
            model, val_loader, criterion, Config.DEVICE, epoch
        )
        
        scheduler.step(val_loss)
        
        print(f"\nEpoch {epoch+1}/{Config.NUM_EPOCHS}")
        print(f"Train - Loss: {train_loss:.4f}, Dice: {train_dice:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}")
        
        # Save best model
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'val_iou': val_iou,
                'val_loss': val_loss,
            }, Config.BEST_MODEL_PATH)
            print(f"✓ Saved best model with Dice: {val_dice:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'val_iou': val_iou,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"✓ Saved checkpoint at epoch {epoch+1}")
        
        print("-" * 80)
    
    print(f"\nTraining completed! Best validation Dice: {best_val_dice:.4f}")
    print(f"Best model saved at: {Config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()