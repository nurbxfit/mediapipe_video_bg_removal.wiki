```py
import cv2
import os
import numpy as np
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


def main():
    input_image = os.path.join('input','input-kid.png')
    frame = cv2.imread(input_image)
   
    segmenter = segmentation.init_segmenter(running_mode='image')
    result = segmentation.get_segmented_frame(frame,segmenter)
    mask = result.category_mask
    mask = mask.numpy_view()

    mask_eroded = expand_mask(mask)
    bg_only = get_bg_only(frame,mask_eroded)
    blurred_mask_eroded = blur_frame(mask_eroded)
    person_only = get_person_only(frame,mask_eroded)
    blurred_main_frame = blur_frame(frame)
    combined_frame = cv2.bitwise_and(person_only,person_only,mask=(1 - mask_eroded))
    combined_frame += cv2.bitwise_and(blurred_main_frame,blurred_main_frame,mask=mask_eroded)
    # combined_frame += cv2.bitwise_and(frame,frame,mask=blurred_mask_eroded)


    cv2.imshow('Original',frame)
    cv2.imshow('Result',mask)
    cv2.imshow('mask_eroded',mask_eroded)
    cv2.imshow('blurred_mask_eroded',blurred_mask_eroded)

    cv2.imshow('bg_only',bg_only)
    cv2.imshow('person_only',person_only)
    cv2.imshow('blurred_frame',blurred_main_frame)
    cv2.imshow('combined_frame',combined_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
```