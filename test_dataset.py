from datapipe.datasets import CustomMosaicDataset
import cv2
import numpy as np
import os

# 1. Initialize your dataset
#ds = CustomMosaicDataset('../auto_labeled_dataset/v2/images/val', '../auto_labeled_dataset/v2/labels/val')
ds = CustomMosaicDataset('./s1', './t1')

# 2. Create an output directory
output_dir = './previews'
os.makedirs(output_dir, exist_ok=True)

# 3. Loop through a few samples
num_previews = min(20, len(ds))

for i in range(num_previews):
    sample = ds[i]
    image_tensor = sample['lq'] if isinstance(sample, dict) else sample[0]
    
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    img_np = ((img_np + 1.0) / 2.0 * 255.0) 
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f'{output_dir}/preview_{i}.png', img_bgr)

print(f"Saved {num_previews} preview images to {output_dir}")