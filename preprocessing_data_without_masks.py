import numpy as np
import nibabel as nib
import glob
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()

TEST_DATASET_PATH='./MICCAI_BraTS_2018_Data_Validation'
t2_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Validation/*/*t2.nii'))
t1ce_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Validation/*/*t1ce.nii'))
flair_list = sorted(glob.glob('./MICCAI_BraTS_2018_Data_Validation/*/*flair.nii'))

for img in range(len(t2_list)): 
    print("Now preparing image without mask number: ", img)
      
    temp_image_t2=nib.load(t2_list[img]).get_fdata()
    temp_image_t2=scaler.fit_transform(temp_image_t2.reshape(-1, temp_image_t2.shape[-1])).reshape(temp_image_t2.shape)
   
    temp_image_t1ce=nib.load(t1ce_list[img]).get_fdata()
    temp_image_t1ce=scaler.fit_transform(temp_image_t1ce.reshape(-1, temp_image_t1ce.shape[-1])).reshape(temp_image_t1ce.shape)
   
    temp_image_flair=nib.load(flair_list[img]).get_fdata()
    temp_image_flair=scaler.fit_transform(temp_image_flair.reshape(-1, temp_image_flair.shape[-1])).reshape(temp_image_flair.shape)
    
    temp_combined_images = np.stack([temp_image_flair, temp_image_t1ce, temp_image_t2], axis=3)
    temp_combined_images=temp_combined_images[56:184, 56:184, 13:141]
    print("Save Me")
    np.save('./input_data_3channels_for_prediction/images_for_prediction/image_'+str(img)+'.npy', temp_combined_images)



