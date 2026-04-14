#!/usr/bin/env python3
"""
OmniParser v2 analysis - using downloaded local weights
"""
import sys
import os
sys.path.insert(0, '/workspaces/omo/OmniParser')
os.chdir('/workspaces/omo/OmniParser')

import warnings
warnings.filterwarnings('ignore')

import torch
from PIL import Image

def analyze_with_local_weights():
    """Analyze using locally cached models"""
    image_path = '/workspaces/omo/Screenshot 2026-04-09 220907.png'
    
    print(f"📸 Loading image: {image_path}")
    image = Image.open(image_path)
    print(f"📏 Image size: {image.size} pixels")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Using device: {device}")
    
    try:
        print("\n📦 Loading OmniParser components...")
        from util.utils import get_yolo_model, check_ocr_box
        
        # Load YOLO model
        print("⚙️  Loading YOLO detection model...")
        som_model = get_yolo_model(model_path='weights/icon_detect/model.pt')
        print("✅ YOLO model loaded!")
        
        # Run OCR
        print("🔍 Running OCR (text detection)...")
        (text, ocr_bbox), _ = check_ocr_box(
            image, 
            display_img=False, 
            output_bb_format='xyxy', 
            easyocr_args={'text_threshold': 0.8}, 
            use_paddleocr=False
        )
        print(f"✅ OCR complete - found {len(text)} text regions")
        
        # Print OCR results
        print("\n" + "="*70)
        print("📋 OCR TEXT DETECTION RESULTS:")
        print("="*70)
        for i, t in enumerate(text[:20]):  # Show first 20
            if t.lower() in ['select', 'file', 'select file', 'button']:
                print(f"   ✨ [{i}] '{t}' <- RELEVANT TEXT")
            else:
                print(f"   [{i}] '{t}'")
        
        # Run YOLO detection
        print("\n" + "="*70)
        print("🎯 YOLO UI ELEMENT DETECTION:")
        print("="*70)
        
        results = som_model.predict(source=str(image_path), conf=0.05, iou=0.7, verbose=False)
        
        if len(results) > 0:
            boxes = results[0].boxes
            print(f"✅ Detected {len(boxes)} UI elements\n")
            
            # Analyze detections
            select_file_found = False
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                width = x2 - x1
                height = y2 - y1
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Filter for button-like size and position
                if (30 < height < 120 and 30 < width < 400 and 200 < cy < 500):
                    
                    # Try to extract color from region
                    try:
                        region = image.crop((x1, y1, x2, y2))
                        pixels = list(region.getdata())
                        
                        # Calculate average color
                        if pixels and isinstance(pixels[0], tuple) and len(pixels[0]) >= 3:
                            r_vals = [p[0] for p in pixels]
                            g_vals = [p[1] for p in pixels]
                            b_vals = [p[2] for p in pixels]
                            
                            avg_r = sum(r_vals) / len(r_vals)
                            avg_g = sum(g_vals) / len(g_vals)
                            avg_b = sum(b_vals) / len(b_vals)
                            
                            # Check if reddish (red button)
                            if avg_r > avg_g + 30 and avg_r > avg_b + 30:
                                print(f"🎯 FOUND RED BUTTON (likely 'Select File'!):")
                                print(f"   Position: ({x1}, {y1}) to ({x2}, {y2})")
                                print(f"   Size: {width}x{height} pixels")
                                print(f"   Color: RGB({int(avg_r)}, {int(avg_g)}, {int(avg_b)})")
                                print(f"   Detection Confidence: {conf:.3f}")
                                print(f"\n   ⭐ CENTER CLICK COORDINATES: ({cx}, {cy}) ⭐\n")
                                
                                # Save cropped button for verification
                                region.save('/workspaces/omo/detected_select_file_button.png')
                                print(f"   Button snapshot saved: /workspaces/omo/detected_select_file_button.png")
                                select_file_found = True
                                break
                    except:
                        pass
            
            if not select_file_found:
                print("⚠️  Red button not found with color analysis.")
                print("📍 All button-sized detections:\n")
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    width = x2 - x1
                    height = y2 - y1
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    
                    if (30 < height < 120 and 30 < width < 400):
                        print(f"   [{i}] Size: {width}x{height} | Center: ({cx}, {cy}) | Conf: {conf:.2f}")
                
                print("\n📍 Based on visual inspection, the red button is approximately at: (675, 415)")
        
        print("\n" + "="*70)
        print("✅ OmniParser v2 Analysis Complete!")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = analyze_with_local_weights()
    sys.exit(0 if success else 1)
