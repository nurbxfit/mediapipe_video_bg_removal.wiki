```python
def run_case_nine(frame,new_bg,person_mask,overlay=None):
    frame = cv2.cvtColor(frame,cv2.COLOR_RGBA2RGB)
    new_bg = cv2.cvtColor(new_bg,cv2.COLOR_RGBA2RGB)

    # resizing for operation
    # new_bg = cv2.resize(new_bg,(frame.shape[1],frame.shape[0]))
    new_bg = cv2.resize(new_bg,(720,1280)) # not sure how to make it 1080 x 1920
    # frame = cv2.resize(frame,(new_bg.shape[1],new_bg.shape[0]))


    target_width = 1000
    target_height = int(target_width * new_bg.shape[1] / new_bg.shape[0])
    frame = cv2.resize(frame, (target_height,target_width), interpolation=cv2.INTER_AREA)

    person_mask = cv2.resize(person_mask,(frame.shape[1],frame.shape[0]))

    # get background with initial person mask



    # Calculate offsets for centering on the background
    x_offset = int((new_bg.shape[1] - frame.shape[1]) / 2)
    y_offset = int((new_bg.shape[0] - frame.shape[0]) )

    # Create ROI in background for the frame
    roi = new_bg[y_offset:y_offset + frame.shape[0], x_offset:x_offset + frame.shape[1]]

   
    # blurring the mask for blending
    person_mask = cv2.bitwise_not(person_mask)
    person_mask_expanded = manipulator.expand_mask(person_mask, iterations=3)

    blurred_mask = cv2.blur(person_mask,(21,21))
    blurred_mask = cv2.normalize(blurred_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    blurred_maskf = (blurred_mask/255).astype(np.float64)
    blurred_maskf = cv2.merge([blurred_maskf,blurred_maskf,blurred_maskf])

    # person without_bg 
    frame_without_bg = (blurred_maskf * frame).astype(np.uint8)
    frame_without_person = ((1-blurred_maskf) * frame).astype(np.uint8)
    blurred_frame_without_person = cv2.blur(frame_without_person,(17,17))

    person_with_blurred_bg = blurred_frame_without_person + frame_without_bg

    mask = cv2.blur(person_mask_expanded,(57,57))
    # mask = cv2.medianBlur(person_mask_expanded,ksize=31)
    mask = cv2.normalize(mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    maskf = (mask/255).astype(np.float64)
    maskf = cv2.merge([maskf,maskf,maskf])



     # Perform element-wise multiplication and update background ROI
    # blended_roi = (maskf * frame).astype(np.uint8)
    person_without_bg = (maskf * person_with_blurred_bg).astype(np.uint8)
    roi_with_person_cutout = ((1-maskf) * roi).astype(np.uint8)

    person_on_new_bg = person_without_bg + roi_with_person_cutout

    final = new_bg
    final[y_offset:y_offset + frame.shape[0], x_offset:x_offset + frame.shape[1]] = person_on_new_bg


    return final

```