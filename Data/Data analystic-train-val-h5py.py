#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import os
import re
from PIL import Image
import h5py
from sklearn.model_selection import StratifiedKFold


# In[13]:


img_size = 512
img_size_2 = 512
img_size_1 = 512

train_output_path = 'train.h5'
val_output_path = 'val.h5'

img_dir =  '../Dataset/ISIC2018_Task1-2_Training_Input'
mask_dir = '../Dataset/ISIC2018_Task2_Training_GroundTruth_v3'
img_dir_2019 = '../Dataset/ISIC_2019_Training_Input'
img_dir_2019_csv = '../Dataset/ISIC_2019_Training_GroundTruth.csv'
#synthesized_dir = 'synthetize_image'

IMG_FILE_REGEX = r'ISIC_(\d+).jpg'
MASK_FILE_REGEX = r'ISIC_(\d+)_attribute_(.*).png'

ISIC2019_FILE_REGEX = r'ISIC_(\d+).jpg'

ATTR_TO_INDEX = {
    'globules' : 0,
    'milia_like_cyst' : 1,
    'negative_network' : 2,
    'pigment_network' : 3,
    'streaks' : 4,
}


# # 1. Create an empty dataframe: ISIC2018

# In[3]:


df_ISIC2018 = pd.DataFrame(columns=['image', 'globules', 'milia_like_cyst', 
                                    'negative_network', 'pigment_network', 'streaks'])


# In[4]:


df_ISIC2018.head()


# In[5]:


for img_file in os.listdir( img_dir ):
    if not img_file.endswith('.jpg'): continue
    img_id = str( re.search( IMG_FILE_REGEX, img_file ).group(1) )
    img_name = 'ISIC_' + img_id
    df_append = pd.DataFrame.from_records([{'image': img_name, 'globules': 2, 'milia_like_cyst': 2, 
                                      'negative_network': 2, 'pigment_network': 2, 'streaks': 2}])
    
    df_ISIC2018 = pd.concat([df_ISIC2018, df_append], ignore_index=True) 


# In[6]:


df_ISIC2018.head()


# ## 2. save binary input 

# In[7]:


'''
for mask_file in os.listdir( mask_dir ):
    if not mask_file.endswith('.png'): continue
    mask = Image.open( os.path.join( mask_dir, mask_file ) )
    mask = mask.resize( (img_size, img_size) )
    mask = np.array( mask )
    
    assert mask.shape == (img_size, img_size)
    assert mask.max() <= 255
    
    # decide feature exist or not
    if mask.max() > 0:
        binary_label = 1
    else:
        binary_label = 0
    
    m = re.search(MASK_FILE_REGEX, mask_file)
    
    file_idx = df_ISIC2018[df_ISIC2018['image'].str.contains(m.group(1))].index[0]
    
    if m.group(2) ==  'globules':
        df_ISIC2018.iloc[file_idx, df_ISIC2018.columns.get_loc('globules')] = binary_label
    elif m.group(2) ==  'milia_like_cyst':
        df_ISIC2018.iloc[file_idx, df_ISIC2018.columns.get_loc('milia_like_cyst')]  = binary_label
    elif m.group(2) ==  'negative_network':
        df_ISIC2018.iloc[file_idx, df_ISIC2018.columns.get_loc('negative_network')]  = binary_label
    elif m.group(2) ==  'pigment_network':
        df_ISIC2018.iloc[file_idx, df_ISIC2018.columns.get_loc('pigment_network')]  = binary_label
    elif m.group(2) ==  'streaks':
        df_ISIC2018.iloc[file_idx, df_ISIC2018.columns.get_loc('streaks')]  = binary_label
'''


# In[8]:


#df_ISIC2018.to_csv('df_ISIC2018.csv', index=False)
df_ISIC2018 = pd.read_csv('df_ISIC2018.csv')


# In[9]:


# True
# check  
# all(df_ISIC2018['globules'].values.astype('str') == df_ISIC2018_test['globules'].values.astype('str')) 


# # 2. read ISIC 2019 training Ground Truth

# In[14]:


def read_file(path, col_list):
    df = pd.read_csv(path, usecols = col_list)
    print("There are %d melanomas data and %d nevi data drawn from the ISIC2019 dataset" % (df['MEL'].sum(), df['NV'].sum()))
    
    return df


# In[15]:


ISIC2019_col_list = ['image', 'MEL', 'NV']
df_ISIC2019 = read_file(img_dir_2019_csv, ISIC2019_col_list)
#len(df_ISIC2019) = 25332

# delete downsample string
for i in range(25331):
    df_ISIC2019.iloc[i, df_ISIC2019.columns.get_loc('image')] = str(df_ISIC2019.iloc[i, df_ISIC2019.columns.get_loc('image')][:12])
df_ISIC2019.head()


# # Drop list

# In[16]:


# append TWO 0s columns to isic2018
df_ISIC2018['MEL'] = float(2)
df_ISIC2018['NV'] = float(2)


# In[17]:


Drop_list = []
for j in range(len(df_ISIC2018)):
    img_name = df_ISIC2018.iloc[j].image
    
    if len(df_ISIC2019[df_ISIC2019['image'].str.contains(img_name) == True]) == 0:
        print(img_name,)
        print('index: ', j)
        Drop_list.append(j)
        continue
    
    MEL = int(df_ISIC2019[df_ISIC2019['image'].str.contains(img_name) == True].MEL.values[0])
    NV = int(df_ISIC2019[df_ISIC2019['image'].str.contains(img_name) == True].NV.values[0])
    
    #if MEL == 0 and NV == 0:
        #print('index: ', j)
        #Drop_list.append(j)
    
    df_ISIC2018.iloc[j, df_ISIC2018.columns.get_loc('MEL')]  = MEL
    df_ISIC2018.iloc[j, df_ISIC2018.columns.get_loc('NV')]  = NV


# In[18]:


df_ISIC2018.drop(Drop_list, axis=0, inplace=True)


# In[19]:


df_ISIC2018.reset_index(drop=True, inplace=True)


# # Kfold split train test

# In[20]:


skf = StratifiedKFold(n_splits=5)


# In[21]:


target = df_ISIC2018.loc[:,'MEL']


# In[22]:


# fold_no = 1
# for train_index, val_index in skf.split(df_ISIC2018, target):
#     train = df_ISIC2018.loc[train_index,:]
#     val = df_ISIC2018.loc[val_index,:]
#     train.to_csv('train_fold_' + str(fold_no) + '.csv', index=False)
#     val.to_csv('val_fold_' + str(fold_no) + '.csv', index=False)
#     fold_no += 1


# # Read kfold 1

# In[23]:


df_train_fold1 = pd.read_csv('train_fold_1.csv')
df_val_fold1 = pd.read_csv('val_fold_1.csv')


# In[24]:


# shuffle reindex because label 是 Mel 挤在一起了
df_train_fold1 = df_train_fold1.sample(frac=1).reset_index(drop=True)
df_val_fold1 = df_val_fold1.sample(frac=1).reset_index(drop=True)


# In[25]:


df_train_fold1.MEL.sum()


# In[26]:


df_val_fold1.MEL.sum()


# In[27]:


df_train_fold1


# ## Train h5py

# In[28]:


img_file = df_train_fold1.iloc[5].image + '.jpg'
img_file


# In[29]:


re.search( IMG_FILE_REGEX, img_file )


# In[30]:


int( re.search( IMG_FILE_REGEX, img_file ).group(1) )


# In[31]:


with h5py.File(train_output_path, "w") as f:
    count = len(df_train_fold1)

    # store imgs to h5 file
    images = f.create_dataset( 'images', (count, 3, img_size_1, img_size_2), dtype=np.uint8 )
    image_ids = f.create_dataset( 'image_ids', (count,), dtype=int )
    img_id_to_h5idx = {}
    img_id_to_h5idx_MEL = {}
    
    i = 0
    for idx in range(len(df_train_fold1)):
        print( f'Processing image {i+1}/{count}' )
        img_file = df_train_fold1.iloc[idx].image + '.jpg'
        img = Image.open( os.path.join( img_dir, img_file ) )
        img = img.resize( (img_size_1, img_size_2) )
        img = np.array( img )
        img = img.transpose(2, 0, 1)
        #(3,512,512)
        assert img.shape == (3, img_size_1, img_size_2)
        assert img.max() <= 255
        images[i] = img
        img_id = int( re.search( IMG_FILE_REGEX, img_file ).group(1) )
        image_ids[i] = img_id
        img_id_to_h5idx[ img_id ] = i
        img_id_to_h5idx_MEL[img_id] = df_train_fold1.iloc[idx].MEL
        i += 1
        
    # store masks to h5 file
    i = 0
    masks = f.create_dataset('masks', (count, 5, img_size, img_size), dtype=np.uint8)
    attr_labels = f.create_dataset('labels', (count, 6), dtype=np.uint8)
    for mask_file in os.listdir( mask_dir ):
        if not mask_file.endswith('.png'): continue
        print( f'Processing mask {i+1}/{5*count}' )
        mask = Image.open( os.path.join( mask_dir, mask_file ) )
        mask = mask.resize( (img_size, img_size) )
        mask = np.array( mask )
        assert mask.shape == (img_size, img_size)
        assert mask.max() <= 255
        m = re.search(MASK_FILE_REGEX, mask_file)
        img_id, attr_id = int(m.group(1)), ATTR_TO_INDEX[ m.group(2) ]
        
        try:
            h5idx = img_id_to_h5idx[ img_id ]
            Mel_label = img_id_to_h5idx_MEL[ img_id ]
            masks[ h5idx, attr_id ] = mask 
            if mask.max() > 0:
                attr_labels[h5idx, attr_id] = 1
            attr_labels[ h5idx, 5 ] = Mel_label
            i += 1      
        except:
            print(img_id, "Index doesn't exist!")


# ## Val h5py

# In[32]:


with h5py.File(val_output_path, "w") as f:
    count = len(df_val_fold1)

    # store imgs to h5 file
    images = f.create_dataset( 'images', (count, 3, img_size_1, img_size_2), dtype=np.uint8 )
    image_ids = f.create_dataset( 'image_ids', (count,), dtype=int )
    img_id_to_h5idx = {}
    img_id_to_h5idx_MEL = {}
    
    i = 0
    for idx in range(len(df_val_fold1)):
        print( f'Processing image {i+1}/{count}' )
        img_file = df_val_fold1.iloc[idx].image + '.jpg'
        img = Image.open( os.path.join( img_dir, img_file ) )
        img = img.resize( (img_size_1, img_size_2) )
        img = np.array( img )
        img = img.transpose(2, 0, 1)
        #(3,512,1024)
        assert img.shape == (3, img_size_1, img_size_2)
        assert img.max() <= 255
        images[i] = img
        img_id = int( re.search( IMG_FILE_REGEX, img_file ).group(1) )
        image_ids[i] = img_id
        img_id_to_h5idx[ img_id ] = i
        img_id_to_h5idx_MEL[img_id] = df_val_fold1.iloc[idx].MEL
        
        i += 1
        
    # store masks to h5 file
    i = 0
    masks = f.create_dataset('masks', (count, 5, img_size, img_size), dtype=np.uint8)
    attr_labels = f.create_dataset('labels', (count, 6), dtype=np.uint8)
    for mask_file in os.listdir( mask_dir ):
        if not mask_file.endswith('.png'): continue
        print( f'Processing mask {i+1}/{5*count}' )
        mask = Image.open( os.path.join( mask_dir, mask_file ) )
        mask = mask.resize( (img_size, img_size) )
        mask = np.array( mask )
        assert mask.shape == (img_size, img_size)
        assert mask.max() <= 255
        m = re.search(MASK_FILE_REGEX, mask_file)
        img_id, attr_id = int(m.group(1)), ATTR_TO_INDEX[ m.group(2) ]
        
        
        try:
            h5idx = img_id_to_h5idx[ img_id ]
            Mel_label = img_id_to_h5idx_MEL[ img_id ]
            masks[ h5idx, attr_id ] = mask 
            if mask.max() > 0:
                attr_labels[h5idx, attr_id] = 1
            attr_labels[ h5idx, 5 ] = Mel_label
            i += 1      
        except:
            print(img_id, "Index doesn't exist!")    


# In[ ]:





# In[ ]:




