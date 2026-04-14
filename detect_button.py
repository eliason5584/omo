#!/usr/bin/env python3
"""
Standalone OmniParser analysis using ultralytics directly
"""
import sys
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

from PIL import Image
import torch
from pathlib import Path

def analyze_with_yolo():
    """Use YOLO directly without OmniParser utils"""
    image_path = '/workspaces/omo/Screenshot 2026-04-09 220907.png'
    model_path = '/workspaces/omo/OmniParser/weights/icon_detect/model.pt'
    
    print(f"📸 Loading image: {image_path}")
    image = Image.open(image_path)
    print(f"📏 Image size: {image.size} pixels")
    
    print(f"🔧 Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    try:
        print("⚙️  Loading YOLO model...")
        from ultralytics import YOLO
        
        model = YOLO(model_path)
        print("✅ YOLO model loaded!")
        
        print("🎯 Running detection...")
        results = model.predict(source=str(image_path), conf=0.05, iou=0.7, verbose=False)
        
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes
            
            print(f"\n✅ Detection complete: {len(boxes)} elements found\n")
            
            select_file_found = False
            
            # Analyze each detection
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                width = x2 - x1
                height = y2 - y1
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Red button characteristics
                # - medium sized (roughly button-sized)
                # - located in upper-middle area of page
                #  The Select File button should match these heuristics
                
                if (30 < height < 120 and 30 < width < 400 and  # button-sized
                    200 < cy < 500):  # vertical position
                    
                    # Extract region and check color
                    region = image.crop((x1, y1, x2, y2))
                    pixels = list(region.getdata())
                    
                    # Calculate average color
                    if pixels:
                        avg_r = sum(p[0] if isinstance(p, tuple) else p for p in pixels if isinstance(p, tuple) or p > 0) / max(1, len([p for p in pixels if isinstance(p, tuple) or p > 0]))
                        # Red button detection: high R, low G and B
                        if isinstance(pixels[0], tuple) and len(pixels[0]) >= 3:
                            avg_r = sum(p[0] for p in pixels) / len(pixels)
                            avg_g = sum(p[1] for p in pixels) / len(pixels)
                            avg_b = sum(p[2] for p in pixels) / len(pixels)
                            
                            # Check if it's reddish
                            if avg_r > avg_g + 30 and avg_r > avg_b + 30:
                                print(f"✨ FOUND LIKELY 'SELECT FILE' BUTTON (Red Button)!")
                                print(f"   Position: ({x1}, {y1}) to ({x2}, {y2})")
                                print(f"   Size: {width}x{height} pixels")
                                print(f"   Color: RGB({int(avg_r)}, {int(avg_g)}, {int(avg_b)})")
                                print(f"   Confidence: {conf:.3f}")
                                print(f"\n🎯 CENTER CLICK COORDINATES: ({cx}, {cy})\n")
                                select_file_found = True
                                
                                # Save visualization
                                import shutil
                                region.save('/workspaces/omo/detected_button.png')
                                print(f"   Saved to: /workspaces/omo/detected_button.png")
                                break
            
            if not select_file_found:
                print("⚠️  Red button not found with color detection.")
                print("📋 All large button-like detections:\n")
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    width = x2 - x1
                    height = y2 - y1
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    
                    if (30 < height < 120 and 30 < width < 400):
                        print(f"   [{i}] Size: {width}x{height} | Center: ({cx}, {cy}) | Conf: {conf:.2f}")
                
                # Manual estimate based on screenshot
                print("\n📍 Based on visual inspection of the screenshot:")
                print(f"   The red 'Select File' button appears to be around: (675, 415)")
        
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
    success = analyze_with_yolo()
    sys.exit(0 if success else 1)
