import cv2
import torch
import torchvision as thv
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import make_grid, save_image
from utils import util_sisr
from utils import util_image

def get_transforms(transform_type, kwargs):
    '''
    Accepted optins in kwargs.
        mean: scaler or sequence, for nornmalization
        std: scaler or sequence, for nornmalization
        crop_size: int or sequence, random or center cropping
        scale, out_shape: for Bicubic
        min_max: tuple or list with length 2, for cliping
    '''
    if transform_type == 'default':
        transform = thv.transforms.Compose([
            thv.transforms.ToTensor(),
            thv.transforms.Normalize(mean=kwargs.get('mean', 0.5), std=kwargs.get('std', 0.5)),
        ])
    return transform

class CustomMosaicDataset(Dataset):
    def __init__(self, dir_path, dir_path_extra, 
                 transform_type='default',
                 transform_kwargs={'mean':0.5, 'std':0.5},
                 pch_size=512, show_boxes=False, focus_ratio=0.9):
        self.dir_path = Path(dir_path)
        self.dir_path_extra = Path(dir_path_extra)
        self.pch_size = pch_size
        self.show_boxes = show_boxes
        self.focus_ratio = focus_ratio
        self.transform = get_transforms(transform_type, transform_kwargs)

        
        self.img_paths = sorted([
            p for p in self.dir_path.iterdir() 
            if p.suffix.lower() in ['.jpg', '.jpeg', '.png']
        ])

    def get_coords(self, box, w, h):
        _, x_c, y_c, wb, hb = box
        x1, y1 = int((x_c - wb/2) * w), int((y_c - hb/2) * h)
        x2, y2 = int((x_c + wb/2) * w), int((y_c + hb/2) * h)
        return max(0, x1), max(0, y1), min(w, x2), min(h, y2)

    def apply_mosaic(self, image, bboxes):
        lq_image = image.copy()
        h, w, _ = image.shape
        
        # Randomize mosaic intensity for this specific image
        m_size = np.random.randint(5, 31) 
        
        for box in bboxes:
            x1, y1, x2, y2 = self.get_coords(box, w, h)
            roi = lq_image[y1:y2, x1:x2]
            if roi.size == 0: continue
            
            nw, nh = max(1, (x2-x1)//m_size), max(1, (y2-y1)//m_size)
            temp = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_NEAREST)
            lq_image[y1:y2, x1:x2] = cv2.resize(temp, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
        return lq_image

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        label_path = self.dir_path_extra / img_path.with_suffix('.txt').name

        img_gt = cv2.imread(str(img_path))
        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)
        h, w, _ = img_gt.shape

        # --- FIX: HANDLE SMALL IMAGES (Padding) ---
        # If image is smaller than pch_size, pad using reflection
        pad_h = max(0, self.pch_size - h)
        pad_w = max(0, self.pch_size - w)
        if pad_h > 0 or pad_w > 0:
            img_gt = cv2.copyMakeBorder(img_gt, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            h, w, _ = img_gt.shape
        

        bboxes = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                bboxes = [[float(x) for x in line.split()] for line in f]

        img_lq = self.apply_mosaic(img_gt, bboxes)
        
        img_gt_boxed = None
        if self.show_boxes:
            img_gt_boxed = img_gt.copy()
            for box in bboxes:
                x1, y1, x2, y2 = self.get_coords(box, w, h)
                cv2.rectangle(img_gt_boxed, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # --- SMART CROP LOGIC ---
        use_focus_crop = bboxes and (np.random.random() < self.focus_ratio)
        
        if use_focus_crop:
            target_box = bboxes[np.random.randint(0, len(bboxes))]
            bx1, by1, bx2, by2 = self.get_coords(target_box, w, h)
            
            t_min, t_max = max(0, by2 - self.pch_size), min(h - self.pch_size, by1)
            l_min, l_max = max(0, bx2 - self.pch_size), min(w - self.pch_size, bx1)
            
            top = np.random.randint(min(t_min, t_max), max(t_min, t_max) + 1)
            left = np.random.randint(min(l_min, l_max), max(l_min, l_max) + 1)
        else:
            top = np.random.randint(0, max(1, h - self.pch_size))
            left = np.random.randint(0, max(1, w - self.pch_size))

        top = max(0, min(top, h - self.pch_size))
        left = max(0, min(left, w - self.pch_size))

        def crop_op(img):
            return img[top:top+self.pch_size, left:left+self.pch_size, :]

        res = {
            'lq': self.transform(crop_op(img_lq)),
            'gt': self.transform(crop_op(img_gt)),
        }
        
        if self.show_boxes:
            res['gt_boxed'] = torch.from_numpy(crop_op(img_gt_boxed)).permute(2, 0, 1).float() / 255.0

        return res

def preview_dataset(dataset, num_samples=4, output_filename="mosaic_training_preview.png"):
    dataloader = DataLoader(dataset, batch_size=num_samples, shuffle=True)
    batch = next(iter(dataloader))
    
    lq_imgs = batch['lq']
    gt_side = batch.get('gt_boxed', batch['gt'])
    
    rows = []
    for i in range(num_samples):
        combined_row = torch.cat([lq_imgs[i], gt_side[i]], dim=2)
        rows.append(combined_row)
    
    grid = make_grid(rows, nrow=1, padding=10, pad_value=1.0)
    output_path = Path.cwd() / output_filename
    save_image(grid, str(output_path))
    print(f"Preview saved to: {output_path}")

# To run:
ds = CustomMosaicDataset("mosaic/train/images", "mosaic/train/labels", show_boxes=True)
preview_dataset(ds)