#!/usr/bin/env python3
"""
Analyze screenshot with OmniParser v2 to find 'Select File' button coordinates
"""
import sys
import os

# Handle missing libGL by using headless opencv
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
sys.path.insert(0, '/workspaces/omo/OmniParser')

import torch
from PIL import Image
import argparse
from pathlib import Path

# Add util path
os.chdir('/workspaces/omo/OmniParser')

def analyze_with_omniparser(image_path):
    """Analyze image with OmniParser v2"""
    print(f"📸 Loading image: {image_path}")
    
    try:
        from util.utils import (
            get_som_labeled_img, 
            get_caption_model_processor, 
            get_yolo_model, 
            check_ocr_box
        )
        
        # Initialize model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🔧 Using device: {device}")
        
        # Load YOLO model for detection
        som_model = get_yolo_model(model_path='weights/icon_detect/model.pt')
        print("✅ Loaded YOLO detection model")
        
        # Load caption model
        caption_model_processor = get_caption_model_processor(
            model_name='Florence',
            model_name_or_path='weights/icon_caption_florence',
            device=device
        )
        print("✅ Loaded caption model")
        
        # Load image
        image = Image.open(image_path)
        print(f"📏 Image size: {image.size}")
        
        # Prepare OCR
        print("🔍 Running OCR...")
        (text, ocr_bbox), _ = check_ocr_box(
            image, 
            display_img=False, 
            output_bb_format='xyxy', 
            easyocr_args={'text_threshold': 0.8}, 
            use_paddleocr=False
        )
        print(f"✅ OCR complete - found {len(text)} text regions")
        
        # Get labeled image with coordinates
        print("🎯 Detecting UI elements...")
        box_overlay_ratio = max(image.size) / 3200
        draw_bbox_config = {
            'text_scale': 0.8 * box_overlay_ratio,
            'text_thickness': max(int(2 * box_overlay_ratio), 1),
            'text_padding': max(int(3 * box_overlay_ratio), 1),
            'thickness': max(int(3 * box_overlay_ratio), 1),
        }
        
        dino_labeled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image,
            som_model,
            BOX_TRESHOLD=0.05,
            output_coord_in_ratio=False,  # Get absolute coordinates
            ocr_bbox=ocr_bbox,
            draw_bbox_config=draw_bbox_config,
            caption_model_processor=caption_model_processor,
            ocr_text=text,
            use_local_semantics=True,
            iou_threshold=0.7,
            scale_img=False,
            batch_size=128
        )
        
        # Save labeled image
        output_path = '/workspaces/omo/analyzed_screenshot.png'
        dino_labeled_img.save(output_path)
        print(f"✅ Saved analyzed image to {output_path}")
        
        # Find "Select File" button
        print("\n" + "="*60)
        print("🔎 SEARCHING FOR 'SELECT FILE' BUTTON")
        print("="*60)
        
        select_file_found = False
        for i, item in enumerate(parsed_content_list):
            # Print all detected elements with their text/description
            if isinstance(item, dict):
                text_desc = item.get('text', item.get('description', str(item)))
                bbox = item.get('bbox', [])
            else:
                text_desc = str(item)
                bbox = []
            
            # Check for "Select File" button
            if 'select' in text_desc.lower() and 'file' in text_desc.lower():
                print(f"\n✨ FOUND 'SELECT FILE'!")
                print(f"   Index: {i}")
                print(f"   Text/Description: {text_desc}")
                print(f"   BBox: {bbox}")
                
                if bbox and len(bbox) >= 4:
                    # Calculate center coordinates
                    x1, y1, x2, y2 = bbox[:4]
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    print(f"   🎯 CENTER COORDINATES: ({center_x}, {center_y})")
                select_file_found = True
        
        if not select_file_found:
            print("\n⚠️  'Select File' button not found in parsed content.")
            print("\n📋 All detected elements:")
            for i, item in enumerate(parsed_content_list[:20]):  # Show first 20
                if isinstance(item, dict):
                    text_desc = item.get('text', item.get('description', str(item)))
                    bbox = item.get('bbox', [])
                else:
                    text_desc = str(item)
                    bbox = []
                print(f"   [{i}] {text_desc[:80]} | bbox: {bbox}")
        
        print("\n" + "="*60)
        print(f"✅ Analysis complete! Total elements detected: {len(parsed_content_list)}")
        print("="*60)
        
        return parsed_content_list, label_coordinates
        
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Please ensure all dependencies are installed: pip install -r requirements.txt")
        return None, None
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze screenshot with OmniParser v2')
    parser.add_argument('--image', type=str, default='/workspaces/omo/Screenshot 2026-04-09 220907.png',
                        help='Path to screenshot image')
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"❌ Image not found: {args.image}")
        sys.exit(1)
    
    analyze_with_omniparser(args.image)
