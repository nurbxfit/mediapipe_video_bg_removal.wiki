```python
def run_case_10(frame,new_bg,person_mask,overlay=None):
    # adjust the color
    frame = cv2.cvtColor(frame,cv2.COLOR_RGBA2RGB)
    new_bg = cv2.cvtColor(new_bg,cv2.COLOR_RGBA2RGB)
    
    # resize new background to desired output
    new_bg = cv2.resize(new_bg,(720,1280))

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
    # nonzero_indices = np.nonzero(frame)

    # Calculate the center coordinates
    offset_y = 100
    center_x = frame.shape[1] / 2 #np.mean(nonzero_indices[1])
    center_y = frame.shape[0] / 2 #np.mean(nonzero_indices[0]) 

    # from the center of person mask, create an oval mask surrounding it
    # Define dimensions of the oval mask
    w = 440  # Width of the oval
    h = 700  # Height of the oval

    # Create an ellipse-shaped mask centered at the calculated center
    oval_mask = np.zeros_like(person_mask)
    oval_mask = cv2.ellipse(oval_mask, (int(center_x), int(center_y) + offset_y ), (int(w/2), int(h/2)), 0, 0, 360, 255, -1)

    # blurr the mask and normalize
    oval_mask_blur_kernel = 99
    blurred_oval_mask = cv2.blur(oval_mask,(oval_mask_blur_kernel,oval_mask_blur_kernel))
    blurred_oval_mask = cv2.normalize(blurred_oval_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # convert to float
    blurred_oval_maskf = (blurred_oval_mask/255).astype(np.float64)
    # create 3 channel mask 
    blurred_oval_maskf = cv2.merge([blurred_oval_maskf,blurred_oval_maskf,blurred_oval_maskf])



    # # roi withhout bg 
    roi_without_bg = ((1-blurred_oval_maskf) * roi).astype(np.uint8) / 255.0


    blurred_frame = cv2.medianBlur(frame,21)
    
    # person only with blurred mask
    person_mask = cv2.bitwise_not(person_mask)
    person_mask = cv2.dilate(person_mask,(99,99))
    person_mask = cv2.blur(person_mask,(71,71))
    person_mask = cv2.normalize(person_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    person_maskf = (person_mask/255).astype(np.float64)
    person_maskf = cv2.merge([person_maskf,person_maskf,person_maskf])
    # convert the mask to have black white background
    # print(f'person_maskf:{person_maskf.shape}')
    # cv2.imshow('person_mask',person_maskf)
    # print(f'frame_below:{frame.shape}')

    person_only = (frame * person_maskf).astype(np.uint8)

    # cv2.imshow('person_only',person_only)

    # person only on blurred frame
    person_on_blurred_frame = cv2.addWeighted(person_only,0.7,blurred_frame,0.3,0) / 255.0

    # cv2.imshow('person_on_blurred_frame',person_on_blurred_frame)
    person_on_blurred_frame_oval_mask = (blurred_oval_maskf * person_on_blurred_frame)
    # cv2.imshow('person_on_blurred_frame_oval_mask',person_on_blurred_frame_oval_mask)

    person_on_blurred_frame_oval_mask_on_roi = (roi_without_bg + person_on_blurred_frame_oval_mask) 

    # print(f'roi:{roi.shape}, {roi.dtype}')
    # print(f'person_on_blurred_frame:{person_on_blurred_frame.shape}, {person_on_blurred_frame.dtype}')


    # add the roi on the actual image
    new_bg[y_offset:y_offset + frame.shape[0], x_offset:x_offset + frame.shape[1]] = person_on_blurred_frame_oval_mask_on_roi *255

    # cv2.imshow('person_on_blurred_frame_oval_mask_on_roi',person_on_blurred_frame_oval_mask_on_roi)
    # cv2.imshow('blended_roi_weighted_person_on_roi',blended_roi_weighted_person_on_roi)
    # cv2.imshow('roi_without_bg',roi_without_bg)
    # cv2.imshow('frame_without_bg',frame_without_bg)
    # cv2.imshow('frame_without_person',frame_without_person)
    # cv2.imshow('blurred_oval_mask',blurred_oval_mask)
    # cv2.imshow('background',background)


    return new_bg

```

## Making the background blurred white 
```python
 white_background = np.ones_like(frame) * 255
    white_background_with_person_cutout = (white_background * (1 - person_maskf)).astype(np.uint8)

    cv2.imshow('white_bg',white_background)
    person_only = (frame * person_maskf).astype(np.uint8)
    cv2.imshow('person_only',person_only)

    person_only_white_bg = person_only + white_background_with_person_cutout
    cv2.imshow('person_only_white_bg',person_only_white_bg)

    # person only on blurred frame
    person_on_blurred_frame = cv2.addWeighted(person_only_white_bg,0.7,blurred_frame,0.3,0) / 255.0

```