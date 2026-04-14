#!/usr/bin/env python3
"""
Simple OmniParser v2 analysis without libGL dependency
"""
import sys
import os
sys.path.insert(0, '/workspaces/omo/OmniParser')
os.chdir('/workspaces/omo/OmniParser')

# Suppress OpenCV warnings
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
os.environ['DISPLAY'] = ''

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
from PIL import Image
from pathlib import Path

def analyze_screenshot():
    """Analyze screenshot with OmniParser"""
    image_path = '/workspaces/omo/Screenshot 2026-04-09 220907.png'
    
    print(f"📸 Loading image: {image_path}")
    image = Image.open(image_path)
    print(f"📏 Image size: {image.size} pixels")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Using device: {device}")
    
    try:
        # Import required functions
        print("📦 Loading OmniParser utilities...")
        from util.utils import get_yolo_model, get_caption_model_processor, check_ocr_box, get_som_labeled_img
        
        # Load YOLO model for detection
        print("⚙️  Loading YOLO detection model...")
        som_model = get_yolo_model(model_path='weights/icon_detect/model.pt')
        
        # Load caption model
        print("⚙️  Loading Florence caption model...")
        caption_model_processor = get_caption_model_processor(
            model_name='Florence',
            model_name_or_path='weights/icon_caption_florence',
            device=device
        )
        
        # Run OCR
        print("🔍 Running OCR with EasyOCR...")
        (text, ocr_bbox), _ = check_ocr_box(
            image, 
            display_img=False, 
            output_bb_format='xyxy', 
            easyocr_args={'text_threshold': 0.8}, 
            use_paddleocr=False
        )
        print(f"✅ OCR completed - found {len(text)} text regions")
        
        # Prepare draw config
        box_overlay_ratio = max(image.size) / 3200
        draw_bbox_config = {
            'text_scale': 0.8 * box_overlay_ratio,
            'text_thickness': max(int(2 * box_overlay_ratio), 1),
            'text_padding': max(int(3 * box_overlay_ratio), 1),
            'thickness': max(int(3 * box_overlay_ratio), 1),
        }
        
        # Run OmniParser
        print("🎯 Running OmniParser detection...")
        dino_labeled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image,
            som_model,
            BOX_TRESHOLD=0.05,
            output_coord_in_ratio=False,
            ocr_bbox=ocr_bbox,
            draw_bbox_config=draw_bbox_config,
            caption_model_processor=caption_model_processor,
            ocr_text=text,
            use_local_semantics=True,
            iou_threshold=0.7,
            scale_img=False,
            batch_size=128
        )
        
        # Save result
        output_path = '/workspaces/omo/analyzed_screenshot.png'
        dino_labeled_img.save(output_path)
        print(f"✅ Saved to: {output_path}")
        
        # Find Select File button
        print("\n" + "="*70)
        print("🔎 SEARCHING FOR UI ELEMENTS AND 'SELECT FILE' BUTTON")
        print("="*70)
        
        select_file_found = False
        for i, item in enumerate(parsed_content_list):
            if isinstance(item, dict):
                text_content = item.get('text', '')
                description = item.get('description', '')
                bbox = item.get('bbox', [])
            else:
                text_content = str(item)
                description = ''
                bbox = []
            
            # Combine text and description for search
            full_text = f"{text_content} {description}".lower()
            
            # Search for "Select File"
            if ('select' in full_text and 'file' in full_text) or 'select file' in full_text:
                print(f"\n✨ FOUND 'SELECT FILE' BUTTON!")
                print(f"   Index: {i}")
                print(f"   Text: {text_content}")
                if description:
                    print(f"   Description: {description}")
                if bbox:
                    print(f"   BBox (pixels): {bbox}")
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        print(f"\n🎯 CENTER CLICK COORDINATES: ({center_x}, {center_y})")
                        print(f"   Left: {x1}, Top: {y1}, Right: {x2}, Bottom: {y2}")
                select_file_found = True
                break
        
        if not select_file_found:
            print("\n⚠️  'Select File' button not found with exact match.")
            print("    Showing all detected button-like elements:\n")
            
            for i, item in enumerate(parsed_content_list):
                if isinstance(item, dict):
                    text_content = item.get('text', '')
                    bbox = item.get('bbox', [])
                else:
                    continue
                
                # Look for button-like items
                if any(word in text_content.lower() for word in ['button', 'select', 'file', 'upload', 'click']):
                    print(f"   [{i}] {text_content}")
                    if bbox and len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        print(f"        Center: ({cx}, {cy}) | BBox: {bbox}")
        
        print("\n" + "="*70)
        print(f"✅ Analysis complete! Total elements: {len(parsed_content_list)}")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == '__main__':
    success = analyze_screenshot()
    sys.exit(0 if success else 1)
