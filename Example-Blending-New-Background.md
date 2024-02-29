```py
import cv2
import os
import numpy as np
from PIL import Image
from utils import segmentation

# note kernel size usually odd number
def expand_mask(frame, kernel_size = 43):
    # inverse_frame = 255 - frame
    kernel = np.ones((kernel_size,kernel_size), np.uint8)
    dilated = cv2.erode(frame, kernel, iterations=1)
    return dilated

def shrink_mask(frame, kernel_size = 15):
    kernel = np.ones((kernel_size,kernel_size), np.uint8)
    dilated = cv2.dilate(frame, kernel, iterations=1)
    return dilated


def get_bg_only(frame,mask):
    bg_without_person = cv2.bitwise_and(frame, frame, mask=mask)
    return bg_without_person

def get_person_only(frame,mask):
    inverse_mask = cv2.bitwise_not(mask)
    person_without_bg = cv2.bitwise_and(frame,frame,mask=inverse_mask)
    return person_without_bg

def blur_frame(frame, kernel_size = 55):
    blurred_frame = cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
    return blurred_frame




def combine_frames(fame1,frame2, mask):
    combined_frame = cv2.bitwise_and(fame1,fame1,mask=(1 - mask))
    combined_frame += cv2.bitwise_and(frame2,frame2,mask=mask)
    return combined_frame

def blend_bg(foreground,background,mask):
    print(f'mask:{mask.shape}')
    print(f'foreground.shape[1::-1]:{foreground.shape[1::-1]}')
    background = cv2.resize(background, (foreground.shape[1], foreground.shape[0]))
    mask = cv2.resize(mask, (foreground.shape[1], foreground.shape[0]))

    print(f"foreground:{foreground.shape}, background:{background.shape}")
  
    cv2.imshow('mask',mask)
    cv2.imshow('background',background)
    opacity = 1
    mask = mask * opacity  / 255
    alpha_mask = np.mean(mask)
    print(f'alpha_mask:{alpha_mask}')
    dest = cv2.addWeighted(foreground,alpha_mask,background,1-alpha_mask,0)
    # return foreground
    return dest


def main():
    input_image = os.path.join('input','input-kid.png')
    new_bg_path = os.path.join('overlays','main-bg.png')
    frame = cv2.imread(input_image)
    new_bg = cv2.imread(new_bg_path)
   
    segmenter = segmentation.init_segmenter(running_mode='image')
    result = segmentation.get_segmented_frame(frame,segmenter, cv2.IMREAD_UNCHANGED)
    mask = result.category_mask
    mask = mask.numpy_view()

    mask_eroded = expand_mask(mask)
    bg_only = get_bg_only(frame,mask_eroded)
    blurred_mask_eroded = blur_frame(mask_eroded)
    person_only = get_person_only(frame,mask_eroded)
    blurred_main_frame = blur_frame(frame)


    combined_frame = combine_frames(person_only,blurred_main_frame,mask=mask_eroded)
    blended_frame = blend_bg(combined_frame,new_bg,mask)
    blended_frame_erode_mask = blend_bg(combined_frame,new_bg,mask_eroded)


    # cv2.imshow('Original',frame)
    cv2.imshow('mask',mask)
    # cv2.imshow('mask_eroded',mask_eroded)
    # cv2.imshow('blurred_mask_eroded',blurred_mask_eroded)

    # cv2.imshow('bg_only',bg_only)
    # cv2.imshow('person_only',person_only)
    cv2.imshow('blurred_main_frame',blurred_main_frame)
    cv2.imshow('combined_frame',combined_frame)
    cv2.imshow('blended_frame',blended_frame)
    cv2.imshow('blended_frame_erode_mask',blended_frame_erode_mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
```