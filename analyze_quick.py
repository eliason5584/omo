#!/usr/bin/env python3
"""
Simple OmniParser v2 analysis - manual approach
"""
import sys
import os
sys.path.insert(0, '/workspaces/omo/OmniParser')
os.chdir('/workspaces/omo/OmniParser')
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'

import warnings
warnings.filterwarnings('ignore')

from PIL import Image
import torch
from pathlib import Path

def analyze_screenshot_simple():
    """Analyze screenshot focusing on UI elements"""
    image_path = '/workspaces/omo/Screenshot 2026-04-09 220907.png'
    
    print(f"📸 Loading image: {image_path}")
    image = Image.open(image_path)
    print(f"📏 Image size: {image.size} pixels")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Using device: {device}")
    
    try:
        print("⚙️  Loading OmniParser models...")
        from util.utils import get_yolo_model
        
        # Load only the YOLO model for UI element detection
        print("📦 Loading YOLO detection model...")
        som_model = get_yolo_model(model_path='weights/icon_detect/model.pt')
        print("✅ YOLO model loaded successfully!")
        
        # Use YOLO for object detection directly
        print("🎯 Running detection on image...")
        results = som_model.predict(image, conf=0.05, iou=0.7)
        
        print(f"\n✅ Detection complete: {len(results)} result(s)")
        
        # Extract detections
        if results and len(results) > 0:
            result = results[0]
            print(f"\n📍 Detected elements: {len(result.boxes)}")
            
            select_file_found = False
            for i, box in enumerate(result.boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().item()
                
                # Calculate center
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Look for large red button-like element
                width = x2 - x1
                height = y2 - y1
                
                # The Select File button should be a moderately sized box
                if 40 < height < 100 and 80 < width < 300:
                    # Check location - should be roughly in the vertical center
                    if 350 < cy < 500:
                        print(f"\n✨ Potential 'Select File' button detected:")
                        print(f"   Position: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
                        print(f"   Size: {width:.0f}x{height:.0f} pixels")
                        print(f"   Confidence: {conf:.3f}")
                        print(f"   🎯 CENTER COORDINATES: ({cx}, {cy})")
                        select_file_found = True
                        
                        # Save cropped region for verification
                        crop = image.crop((int(x1)-5, int(y1)-5, int(x2)+5, int(y2)+5))
                        crop.save(f'/workspaces/omo/button_detection_{i}.png')
            
            if not select_file_found:
                print("\n⚠️  Could not identify 'Select File' button from detections.")
                print("📋 All detections:")
                for i, box in enumerate(result.boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().item()
                    width = x2 - x1
                    height = y2 - y1
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    if i < 10:  # Show first 10
                        print(f"   [{i}] Size: {width:.0f}x{height:.0f} | Center: ({cx}, {cy}) | Conf: {conf:.3f}")
        
        print("\n" + "="*70)
        print("✅ Analysis complete!")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = analyze_screenshot_simple()
    sys.exit(0 if success else 1)
