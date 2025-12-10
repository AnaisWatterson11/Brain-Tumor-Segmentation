import numpy as np
import nibabel as nib
import glob
import tensorflow as tf 
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
TRAIN_DATASET_PATH = './MICCAI_BraTS_2018_Data_Training'

t2_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Training/*/*t2.nii'))
t1ce_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Training/*/*t1ce.nii'))
flair_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Training/*/*flair.nii'))
mask_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Training/*/*seg.nii'))

for img in range(len(t2_list)): 
    print("Now preparing image and masks number: ", img)
      
    temp_image_t2=nib.load(t2_list[img]).get_fdata()
    temp_image_t2=scaler.fit_transform(temp_image_t2.reshape(-1, temp_image_t2.shape[-1])).reshape(temp_image_t2.shape)
   
    temp_image_t1ce=nib.load(t1ce_list[img]).get_fdata()
    temp_image_t1ce=scaler.fit_transform(temp_image_t1ce.reshape(-1, temp_image_t1ce.shape[-1])).reshape(temp_image_t1ce.shape)
   
    temp_image_flair=nib.load(flair_list[img]).get_fdata()
    temp_image_flair=scaler.fit_transform(temp_image_flair.reshape(-1, temp_image_flair.shape[-1])).reshape(temp_image_flair.shape)
        
    temp_mask=nib.load(mask_list[img]).get_fdata()
    temp_mask=temp_mask.astype(np.uint8)
    temp_mask[temp_mask==4] = 3  

    temp_combined_images = np.stack([temp_image_flair, temp_image_t1ce, temp_image_t2], axis=3)
    temp_combined_images=temp_combined_images[56:184, 56:184, 13:141]
    temp_mask = temp_mask[56:184, 56:184, 13:141]
    val, counts = np.unique(temp_mask, return_counts=True)


    if (1 - (counts[0]/counts.sum())) > 0.01:  
        print("Save Me")
        temp_mask= to_categorical(temp_mask, num_classes=4)
        np.save('./input_data_3channels/images/image_'+str(img)+'.npy', temp_combined_images)
        np.save('./input_data_3channels/masks/mask_'+str(img)+'.npy', temp_mask)
        
    else:
        print("useless")   



#Visualization and testing:
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()

TRAIN_DATASET_PATH = './MICCAI_BraTS_2018_Data_Training/'
test_mask=nib.load(TRAIN_DATASET_PATH + 'Brats18_CBICA_AAB_1/Brats18_CBICA_AAB_1_seg.nii').get_fdata()
test_mask=test_mask.astype(np.uint8)
print(np.unique(test_mask))  
test_mask[test_mask==4] = 3  
print(np.unique(test_mask))

test_image_flair=nib.load(TRAIN_DATASET_PATH +  'Brats18_CBICA_AAB_1/Brats18_CBICA_AAB_1_flair.nii').get_fdata()
print(test_image_flair.max())
test_image_flair=scaler.fit_transform(test_image_flair.reshape(-1, test_image_flair.shape[-1])).reshape(test_image_flair.shape)
print(test_image_flair.max())

test_image_t1=nib.load(TRAIN_DATASET_PATH + 'Brats18_CBICA_AAB_1/Brats18_CBICA_AAB_1_t1.nii').get_fdata()
test_image_t1=scaler.fit_transform(test_image_t1.reshape(-1, test_image_t1.shape[-1])).reshape(test_image_t1.shape)

test_image_t1ce=nib.load(TRAIN_DATASET_PATH + 'Brats18_CBICA_AAB_1/Brats18_CBICA_AAB_1_t1ce.nii').get_fdata()
test_image_t1ce=scaler.fit_transform(test_image_t1ce.reshape(-1, test_image_t1ce.shape[-1])).reshape(test_image_t1ce.shape)

test_image_t2=nib.load(TRAIN_DATASET_PATH + 'Brats18_CBICA_AAB_1/Brats18_CBICA_AAB_1_t2.nii').get_fdata()
test_image_t2=scaler.fit_transform(test_image_t2.reshape(-1, test_image_t2.shape[-1])).reshape(test_image_t2.shape)

tumor_slices = np.sum(test_mask, axis=(0, 1))
n_slice = np.argmax(tumor_slices)

plt.figure(figsize=(10, 5))

plt.subplot(231)
plt.imshow(test_image_flair[:,:,n_slice], cmap='gray')
plt.title('Image flair')
plt.subplot(232)
plt.imshow(test_image_t1[:,:,n_slice], cmap='gray')
plt.title('Image t1')
plt.subplot(233)
plt.imshow(test_image_t1ce[:,:,n_slice], cmap='gray')
plt.title('Image t1ce')
plt.subplot(234)
plt.imshow(test_image_t2[:,:,n_slice], cmap='gray')
plt.title('Image t2')
"""plt.subplot(235)
plt.imshow(test_mask[:,:,n_slice])
plt.title('Mask')"""
plt.show()

#Visualization the channel combination and cropping effect effect :
combined_x = np.stack([test_image_flair, test_image_t1ce, test_image_t2], axis=3)
combined_x=combined_x[56:184, 56:184, 13:141]
test_mask = test_mask[56:184, 56:184, 13:141]

tumor_slices = np.sum(test_mask, axis=(0, 1))
n_slice = np.argmax(tumor_slices)
plt.figure(figsize=(12, 8))

plt.subplot(221)
plt.imshow(combined_x[:,:,n_slice, 0], cmap='gray')
plt.title('Image flair')
plt.subplot(222)
plt.imshow(combined_x[:,:,n_slice, 1], cmap='gray')
plt.title('Image t1ce')
plt.subplot(223)
plt.imshow(combined_x[:,:,n_slice, 2], cmap='gray')
plt.title('Image t2')
plt.subplot(224)
plt.imshow(test_mask[:,:,n_slice])
plt.title('Mask')
plt.show()

#splitting the data with masks to training and validation

import splitfolders  

input_folder = './input_data_3channels/'
output_folder = './input_data_128/'
splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.80, .20), group_prefix=None) 



