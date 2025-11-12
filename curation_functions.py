"""MODULE WHICH STORES THE FUNCTIONS NEEDED TO FIX OVERSEGMENTATION IN 3D"""

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
import math
import time
from datetime import datetime

def find_single_flat_edge(img, z_start, label_check, side):
    
    """ 
    outputs the top or bottom z indices where the good segment is flat i.e. a boundary exists
    z_start i
    
    """
    
    # determine whether to go up or down
    # check_sgn dictates where we go up when finding the slice to be checked for flatness
    # adj_sgn dictates which direction the adjacent slice should be in (opposite of check_sgn)
    if side == 'top':
        check_sgn = 1
    elif side == 'bottom':
        check_sgn = -1
    else:
        raise ValueError(r"The 'side' input must be either 'top' or 'bottom'")
        
    adj_sgn = (-check_sgn)
    
    check_slice = img[z_start,:,:]    # slice that we're checking the flatness of
    labinds_slice = np.where(check_slice == label_check)
    arealab_slice = np.shape(labinds_slice)[1]    # area of label at the slice of interest
    
    flatcheck_slice = np.zeros(check_slice.shape)    # finds where the label adjacent to slice is different
    
    z_iter = 0
    flat_reached = False
    
    while not flat_reached:
        
        # slice being checked for flatness
        # if abs(z_iter*check_sgn) > 10:
        #     z_flat = 
        z_check = z_start + z_iter*check_sgn

        if abs(z_check) >= 251:
            z_flat = z_start
            break
        check_slice = img[z_check, :, :]  
        # indices of the 2d slice that correspond to the label being checked
        label_indices_slice = np.where(check_slice == label_check)
        
        if np.shape(label_indices_slice)[1] == 0:
            z_iter+=1
        else:
            # slice that is above/below the slice being checked for flatness
            if abs(z_check + adj_sgn) > 251:
                z_flat = z_start + 3*check_sgn
                flat_reached = True

            else:
                adj_slice = img[z_check + adj_sgn, :, :]    
                
                # area of region where the adjacent label is different to the label being tested
                area_top = np.shape(label_indices_slice)[1]
                counts_notequal = 0

                for i in range(0, area_top):
                    yind = label_indices_slice[0][i]
                    xind = label_indices_slice[1][i]
            #         slice_above = masked_im[:, z_start-1, :]

                    if adj_slice[yind,xind] != check_slice[yind,xind]:
                        flatcheck_slice[yind, xind] = 1
                        counts_notequal+=1

                if counts_notequal >= 42:
                    z_flat = z_check
                    flat_reached = True
                else:
                    z_iter+=1
    
    return z_flat

def find_both_flat_edges(img, label_check):
    
    """
    OUTPUTS THE TOP AND BOTTOM (IN Z) FLAT EDGES OF A PARTICULAR LABEL
    
    """
    
    check_indices = np.where(img == label_check)
    
    if len(check_indices[0]) == 0:
        z_top = 0
        z_bottom = 251
    else:
        z_top = np.min(check_indices[0])
        z_bottom = np.max(check_indices[0])
    
    z_flat_top = find_single_flat_edge(img, z_top, label_check, 'top')
    z_flat_bottom = find_single_flat_edge(img, z_bottom, label_check, 'bottom')
    
    return z_flat_top, z_flat_bottom


def find_centroid(img, label_check, z_check):
    
    """
    FINDS THE CENTROID (X,Y) OF A GIVEN LABEL AT A GIVEN 2D CROSS SECTION ALONG Z OF THE IMAGE
    
    IF THE INPUT 'img' IS 2D THEN ENTER Z_CHECK = 0, OTHERWISE ENTER THE Z VALUE FOR THE 2D CROSS SECTION
    
    """
    
    if z_check == 0:
        inds = np.where(img == label_check)
    else:
        inds = np.where(img[z_check,:,:] == label_check)
    
    cen_row = np.mean(inds[0])
    cen_col = np.mean(inds[1])
    
#     print('  Found them: col_top = %d, col_bottom = %d\n' % (col_top, col_bottom))
    
    return cen_row, cen_col

def find_bad_3d(img, z_flat_top, z_flat_bottom, good_label, dirxn):
    
    """
    Finds the bad labels that need to be fused with good_label as well as the durations taken to find them
    
    Lines 126-159 : initializes everything. Selects the 2d slice to begin with and the direction
    Lines 161-177 : iterates along z until a new label is found
    Lines 186-214 : finds the centroid and area for the new label's slice and then finds booleans for the validity criteria
                  for the bad labels
    
    The while loop (line 45) stops executing when all the bad labels have been found on both sides of the good segment
    
    """
    
    # start_time = time.time()
    
    if dirxn == 'up':
        sgn = -1
#         flat_region = img[z_flat_top,:,:] == good_label
        init_cenrow, init_cencol = find_centroid(img, good_label, z_flat_top)
        current_z = z_flat_top
        z_flat_opposite = z_flat_bottom
        
    elif dirxn == 'down':
        sgn = 1
#         flat_region = img[z_flat_bottom,:,:] == good_label
        init_cenrow, init_cencol = find_centroid(img, good_label, z_flat_bottom)
        current_z = z_flat_bottom
        z_flat_opposite = z_flat_top
    
    else:
        raise ValueError(r"The 'dirxn' input must be either 'up' or 'down'")
    
    bad_labels = np.array([])
    bad_times = np.array([])
    
    current_row = init_cenrow
    current_col = init_cencol
    current_label = good_label
    
    sgn_init = sgn
    z_iter = 1
    total_iters = 0
    
    one_tip_reached = False
    both_tips_reached = False
    
    iter_start = time.time()
    
    # print('sgn is %d' %sgn)
    
    while not (one_tip_reached and both_tips_reached):
        
#         print(one_tip_reached, both_sides_fixed, sgn)
        
        if (one_tip_reached and sgn == sgn_init):    
            sgn = -sgn
        
        if abs(int(current_z + z_iter*sgn)) > 251:
            if one_tip_reached == True:
                    # print('   \nSECOND TIP HAS BEEN REACHED\n')
                    both_tips_reached = True
            else:
                # print('    \nONE TIP HAS BEEN REACHED\n')
                one_tip_reached = True
#                     flat_region = img[z_flat_opposite,:,:] == good_label
                current_row, current_col = find_centroid(img, good_label, z_flat_opposite)
                current_z = z_flat_opposite
                current_label = good_label
        
        else:
            
            # print('... Current z = %d, z_iter = %d, sgn = %d' %(current_z, z_iter, sgn))
            new_label = img[int(current_z + z_iter*sgn), int(current_row), int(current_col)]
            current_counts = len(np.where(img[int(current_z), :, :] == current_label)[0])
            
            if new_label == current_label:
                current_row, current_col = find_centroid(img[int(current_z + z_iter*sgn), :, :] == current_label, True, 0)
                current_counts = np.count_nonzero(img[int(current_z + z_iter*sgn), :, :] == current_label)
                z_iter+=1
                
            else:
                prev_counts = current_counts
                new_z = current_z + z_iter*sgn  # the z slice we have currently arrived at i.e. edge of new_label
                new_cenrow, new_cencol = find_centroid(img, new_label, new_z) # these are the centroids of new_label at new_z
                current_counts = np.count_nonzero(img[new_z,:,:] == new_label)
    #             print(prev_counts, current_counts)
                new_seg_iters = z_iter
                total_iters+=new_seg_iters
                z_iter = 1

                criteria_start_time = time.time()
                # CHECKING IF THE CENTROIDS ARE CLOSE 
                center_start_time = time.time()
                centers_close = (math.sqrt((new_cenrow-current_row)**2 + (new_cencol-current_col)**2) < 50)
                center_criteria_duration = time.time() - center_start_time
                # WANT THE ADJACENT SLICE'S AREA TO BE LESS THAN THE CURRENT ONE AS WE DESIRE A TAPERING SHAPE
                area_start_time = time.time()
                areas_close = (prev_counts >= current_counts)
                area_criteria_duration = time.time() - area_start_time
                
                # we are setting a constraint on the thickness of the bad segments. This limit is 5 px.
                vol_criteria_start_time = time.time()
    #             new_indices = np.where(img == new_label)
    #             new_z_bounds = np.max(new_indices[0]) - np.min(new_indices[0])
    #             new_vol_small = new_z_bounds <= 5
                new_z_bounds = new_seg_iters
                new_vol_small = new_z_bounds <= 5
                vol_criteria_duration = time.time() - vol_criteria_start_time
                
                if centers_close and areas_close and new_vol_small:   
                    bad_labels = np.append(bad_labels, new_label)
                    current_label = new_label
                    current_col = new_cencol
                    current_row = new_cenrow
                    current_z = new_z
                    
                    bad_time_taken = time.time() - iter_start
                    bad_times = np.append(bad_times, bad_time_taken)
                    iter_start = time.time()
    #                 print('\nMoving on to next bad segment:')
                    
                # a tip is reached
                elif (not centers_close) or (not areas_close) or (not new_vol_small):
                    
                    if one_tip_reached == True:
                        # print('   \nSECOND TIP HAS BEEN REACHED\n')
                        both_tips_reached = True
                    else:
                        # print('    \nONE TIP HAS BEEN REACHED\n')
                        one_tip_reached = True
    #                     flat_region = img[z_flat_opposite,:,:] == good_label
                        current_row, current_col = find_centroid(img, good_label, z_flat_opposite)
                        current_z = z_flat_opposite
                        current_label = good_label
                    
                    bad_time_taken = time.time() - iter_start
                    bad_times = np.append(bad_times, bad_time_taken)
                    iter_start = time.time()
                        
    # print('Time taken to find all the bad labels = ' + str(time.time()-start_time) + ' s')
    # print('Total number of iterations = %d' %total_iters)
    # print('Number of bad labels = %d' %(len(bad_labels)))
    # print('Avg time taken per bad label = %.4f s\n' %np.mean(bad_times))

    return bad_labels, bad_times


# BRING IT ALL TOGETHER

def find_and_fix_bad_labels_3d(img, good_label):

    """
    Performs the above functions one by one and then fuses the bad labels to the good one.
    """
    
    # find flat edges
    z_flat_top, z_flat_bottom = find_both_flat_edges(img, good_label)
    
    #find bad segments
    bad_labels, _ = find_bad_3d(img, z_flat_top, z_flat_bottom, good_label, 'up')
    
    '''Using the numpy isin function instead'''
    
    mask = np.isin(img, bad_labels)
    img[mask] = good_label

    return

def find_all_good_labels(img):
    
    df = regionprops_table(img, properties=('label','area','centroid','bbox','area_bbox'))
    
    goodbad_array = np.array([])
    for i in range(len(df['label'])):
        label_check = df['label'][i]
        bz = [df['bbox-0'][i], df['bbox-3'][i]]
        bx = [df['bbox-1'][i], df['bbox-4'][i]]
        by = [df['bbox-2'][i], df['bbox-5'][i]]

        for y_scan in range(by[0], by[1]):
            scan_slice = img[bz[0]:bz[1], bx[0]:bx[1], y_scan]
            if np.count_nonzero(scan_slice == label_check) >= 1000:
                goodbad_array = np.append(goodbad_array, 1)
                break
            elif (y_scan == by[1] - 1):
                goodbad_array = np.append(goodbad_array, 0)
                break
    
    goodinds = np.where(goodbad_array == 1)
    good_labels = df['label'][goodinds]
    num_bad_labels = len(df['label']) - len(good_labels)
    
    return good_labels, num_bad_labels

def automated_curation(img):

    good_labels, num_bads_before_curation = find_all_good_labels(img)
    '''The above line finds the 'good' labels for which the oversegmentation will
    be fixed'''

    num_goods_before_curation = len(good_labels)
    decade_intervals = int(num_goods_before_curation / 10)
    # good_labels_1 = good_labels[:num_goods_before_curation]
    # good_labels_2 = good_labels[num_goods_before_curation:]
    good_labels = good_labels[:int(0.95*num_goods_before_curation)]
    curation_start = time.time()

    curated_label_count = 0

    '''This for loop goes over all the good labels and fixes them'''
    for label_to_fix in good_labels:
        curated_label_count+=1
        # if curated_label_count % 50 == 0:
        print('Fixing label value %d; %d of %d...' %(label_to_fix, curated_label_count, num_goods_before_curation))

        find_and_fix_bad_labels_3d(img, label_to_fix)
        print('... Done!')

    print('\n')

    # df_after = regionprops_table(img, properties=('label','area','centroid','bbox','area_bbox'))
    _, num_bads_after_curation = find_all_good_labels(img)
    reduction_pct = 100 * (num_bads_after_curation) / num_bads_before_curation
    print('Number of bad segments has been reduced by %.2f %%\n' %reduction_pct)

    print('Total time taken = %.2f s\n' %(time.time()-curation_start))

    return

def test_fn(label_value):
    print(label_value)