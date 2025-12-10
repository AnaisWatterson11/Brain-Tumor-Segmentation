import numpy as np
from keras.models import load_model
import os
from custom_data_generator import imageLoader
from scipy.spatial.distance import directed_hausdorff

# Load the model
my_model = load_model('brats_3dbackup.hdf5', compile=False)

# Directories
train_img_dir = './input_data_128/train/images/'
train_mask_dir = './input_data_128/train/masks/'
val_img_dir = './input_data_128/val/images/'
val_mask_dir = './input_data_128/val/masks/'

# List files
val_img_list = sorted(os.listdir(val_img_dir))
val_mask_list = sorted(os.listdir(val_mask_dir))

def get_labels(y_pred):
    return np.argmax(y_pred, axis=-1)

def hausdorff_distance(y_true, y_pred):
    if np.sum(y_pred) == 0 or np.sum(y_true) == 0:
        return float('inf')
    return max(directed_hausdorff(y_true, y_pred)[0], directed_hausdorff(y_pred, y_true)[0])

def calculate_hausdorff(y_true, y_pred):
    y_true = get_labels(y_true)
    y_pred = get_labels(y_pred)
    
    # Whole Tumor (WT)
    wt_true = (y_true > 0).astype(int)
    wt_pred = (y_pred > 0).astype(int)
    hd_wt = hausdorff_distance(np.argwhere(wt_true), np.argwhere(wt_pred))
    
    # Tumor Core (TC)
    tc_true = ((y_true == 1) | (y_true == 2)).astype(int)
    tc_pred = ((y_pred == 1) | (y_pred == 2)).astype(int)
    hd_tc = hausdorff_distance(np.argwhere(tc_true), np.argwhere(tc_pred))
    
    # Enhancing Tumor (ET)
    et_true = (y_true == 3).astype(int)
    et_pred = (y_pred == 3).astype(int)
    hd_et = hausdorff_distance(np.argwhere(et_true), np.argwhere(et_pred))
    
    return hd_wt, hd_tc, hd_et

# Calculate Hausdorff distances
hausdorff_scores = {"wt": [], "tc": [], "et": []}

for img_file, mask_file in zip(val_img_list, val_mask_list):
    img = np.load(os.path.join(val_img_dir, img_file))
    mask = np.load(os.path.join(val_mask_dir, mask_file))
    
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    pred_mask = my_model.predict(img)
    
    hd_wt, hd_tc, hd_et = calculate_hausdorff(mask, pred_mask[0])
    
    hausdorff_scores["wt"].append(hd_wt)
    hausdorff_scores["tc"].append(hd_tc)
    hausdorff_scores["et"].append(hd_et)

# Calculate average Hausdorff distances
avg_hd_wt = np.mean([d for d in hausdorff_scores["wt"] if d != float('inf')])
avg_hd_tc = np.mean([d for d in hausdorff_scores["tc"] if d != float('inf')])
avg_hd_et = np.mean([d for d in hausdorff_scores["et"] if d != float('inf')])

print(f"Average Hausdorff Distance for Whole Tumor (WT): {avg_hd_wt}")
print(f"Average Hausdorff Distance for Tumor Core (TC): {avg_hd_tc}")
print(f"Average Hausdorff Distance for Enhancing Tumor (ET): {avg_hd_et}")
