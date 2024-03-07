This example the overlay is a bad quality image, butI use the blur float technique and make it blended well 
```python
def run_case_13(frame,new_bg,person_mask,overlay=None):
    overlay = cv2.resize(overlay,(config['DESIRED_WIDTH'],config['DESIRED_HEIGHT']))

    # adjust the color
    frame = cv2.cvtColor(frame,cv2.COLOR_RGBA2RGB)
    new_bg = cv2.cvtColor(new_bg,cv2.COLOR_RGBA2RGB)
    
    # resize new background to desired output
    desired_width = config['DESIRED_WIDTH']
    desired_height = config['DESIRED_HEIGHT']
    new_bg = cv2.resize(new_bg,(desired_width,desired_height))

    # resize mask and frame to matching the background
    target_width = 1000
    target_height = int(target_width * new_bg.shape[1] / new_bg.shape[0])
    frame = cv2.resize(frame, (target_height,target_width), interpolation=cv2.INTER_AREA)

    person_mask = cv2.resize(person_mask,(frame.shape[1],frame.shape[0]))

    # Calculate offsets for centering on the background
    x_offset = int((new_bg.shape[1] - frame.shape[1]) / 2)
    y_offset = int((new_bg.shape[0] - frame.shape[0]) )

    # Create ROI in background for the frame
    roi = new_bg[y_offset:y_offset + frame.shape[0], x_offset:x_offset + frame.shape[1]]


    # get the center of person mask 
    # Get non-zero indices (where the mask is True)
    nonzero_indices = np.nonzero(frame)

    # Calculate the center coordinates
    offset_y = 10
    # center_x = frame.shape[1] / 2 #np.mean(nonzero_indices[1])
    # center_y = frame.shape[0] / 2 #np.mean(nonzero_indices[0]) 
    center_x = np.mean(nonzero_indices[1])
    center_y = np.mean(nonzero_indices[0]) 

    # from the center of person mask, create an oval mask surrounding it
    # Define dimensions of the oval mask
    w = 450  # Width of the oval
    h = 800  # Height of the oval

    # Create an ellipse-shaped mask centered at the calculated center
    oval_mask = np.zeros_like(person_mask)
    oval_mask = cv2.ellipse(oval_mask, (int(center_x), int(center_y) + offset_y ), (int(w/2), int(h/2)), 0, 0, 360, 255, -1)

    # blurr the mask and normalize
    oval_mask_blur_kernel = 111
    blurred_oval_mask = cv2.blur(oval_mask,(oval_mask_blur_kernel,oval_mask_blur_kernel))
    blurred_oval_mask = cv2.normalize(blurred_oval_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # convert to float
    blurred_oval_maskf = (blurred_oval_mask/255).astype(np.float64)
    # create 3 channel mask 
    blurred_oval_maskf = cv2.merge([blurred_oval_maskf,blurred_oval_maskf,blurred_oval_maskf])



    # # roi withhout bg 
    roi_without_bg = ((1-blurred_oval_maskf) * roi).astype(np.uint8) / 255.0


    blurred_frame = cv2.blur(frame,(7,7))
    # blurred_frame = cv2.addWeighted(blurred_frame,0.3,roi,0.7,0)

    # cv2.imshow('Blurred_frame',blurred_frame)
    
    # person only with blurred mask
    kernel = np.ones((27, 27), np.uint8) 
    person_mask = cv2.erode(person_mask,kernel)
    person_mask = cv2.bitwise_not(person_mask)
    person_mask = cv2.blur(person_mask,(21,21))
    person_mask = cv2.normalize(person_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    person_maskf = (person_mask/255).astype(np.float64)
    person_maskf = cv2.merge([person_maskf,person_maskf,person_maskf])
    # convert the mask to have black white background
    # print(f'person_maskf:{person_maskf.shape}')
    # cv2.imshow('person_mask',person_maskf)
    # print(f'frame_below:{frame.shape}')
    white_background = np.ones_like(frame) * 255
    white_background_with_person_cutout = (white_background * (1 - person_maskf)).astype(np.uint8)

    blurred_frame_with_person_cutout = (blurred_frame * (1-person_maskf)).astype(np.uint8)

    # cv2.imshow('white_bg',white_background)
    person_only = (frame * person_maskf).astype(np.uint8)
    # cv2.imshow('person_only',person_only)

    person_only_white_bg = person_only + white_background_with_person_cutout
    # cv2.imshow('person_only_white_bg',person_only_white_bg)

    # person only on blurred frame
    # person_on_blurred_frame = cv2.addWeighted(person_only_white_bg,0.8,blurred_frame,0.3,0) / 255.0
    person_on_blurred_frame = (person_only + blurred_frame_with_person_cutout) 

    
    # cv2.imshow('person_on_blurred_frame',person_on_blurred_frame)
    person_on_blurred_frame_oval_mask = (blurred_oval_maskf * person_on_blurred_frame) /255
    # cv2.imshow('person_on_blurred_frame_oval_mask',person_on_blurred_frame_oval_mask)

    person_on_blurred_frame_oval_mask_on_roi = (roi_without_bg + person_on_blurred_frame_oval_mask) 

    # print(f'roi:{roi.shape}, {roi.dtype}')
    # print(f'person_on_blurred_frame:{person_on_blurred_frame.shape}, {person_on_blurred_frame.dtype}')


    # add the roi on the actual image
    background = new_bg.copy()
    background[y_offset:y_offset + frame.shape[0], x_offset:x_offset + frame.shape[1]] = person_on_blurred_frame_oval_mask_on_roi *255

    overlay_mask = cv2.inRange(overlay,np.array([0,0,0]),np.array([0,0,0]))
    overlay_mask = np.repeat(overlay_mask[...,np.newaxis],3,axis=-1)
    overlay_mask = np.repeat(overlay_mask, 3, axis=-1)[:, :, :1]  # Keep only one channel
    overlay_mask = cv2.blur(overlay_mask,(21,21))
    overlay_mask = cv2.normalize(overlay_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    overlay_maskf = (overlay_mask/255).astype(np.float64)
    overlay_maskf = cv2.merge([overlay_maskf,overlay_maskf,overlay_maskf])
    # Ensure overlay_mask is uint8
    # overlay_mask = overlay_mask.astype(np.uint8)
    cv2.imshow('overlay_maskf',overlay_maskf)
    print(f'overlay_mask:{overlay_mask.shape}, dtype: {overlay_mask.dtype}')
    print(f'new_bg:{new_bg.shape}, dtype: {new_bg.dtype}')
    # bg_with_overlay_cut = cv2.bitwise_and(new_bg,new_bg,mask=overlay_maskf)
    bg_with_overlay_cut = (background * overlay_maskf).astype(np.uint8)
    overlay_with_bg_cut = (new_bg * (1 - overlay_maskf)).astype(np.uint8)

    cv2.imshow('overlay_with_bg_cut',overlay_with_bg_cut)
    # overlay_with_bg_cut = 

    # output = cv2.addWeighted(new_bg,0.6,overlay,0.4,0)
    output = bg_with_overlay_cut + overlay_with_bg_cut
    return output
```