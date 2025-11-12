import numpy as np
from skimage.io import imread
from skimage.io import imsave

import curation_functions as crf
import time
from datetime import datetime

RAW_IMAGE_PATH = "gfp_rescaled_plantseg_20220307.tif"
# FILTERED_IMAGE_PATH = "CellBoundary_filtered_substack_rescaled_plantseg_20220323_clean.tif"
FILTERED_IMAGE_PATH = ""
RAW_SEGMENTATION_PATH = "CellBoundary_filtered_substack_rescaled_plantseg_20220323_segmentation.tif"
# TISSUE_SEGMENTATION_PATH = "CellBoundary_filtered_substack_rescaled_plantseg_20220323_clean.tif"
# FIXED_SEGMENTATION_PATH = "copy_fixed_" + RAW_SEGMENTATION_PATH
TISSUE_SEGMENTATION_PATH = "/nas/groups/iber/Projects/3d_cell_segmentation/tutorial_data/tissue_mask.tif"

seg_im = imread(RAW_SEGMENTATION_PATH)
tissue_mask_im = imread(TISSUE_SEGMENTATION_PATH)

masked_im = np.multiply(seg_im, tissue_mask_im)
# del seg_im, tissue_mask_im

crf.automated_curation(masked_im)

now = datetime.now()
SAVE_PATH = now.strftime("%Y_%m%d") + "_" + now.strftime("%H%M%S") + "_FIXED_SEGMENTATION.tif"
imsave(SAVE_PATH, masked_im)

print('File saved; name is ' + SAVE_PATH)