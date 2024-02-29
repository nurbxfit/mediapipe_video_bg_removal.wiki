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

def blur_person_bg(frame, mask, kernel_size = 55):

   # Apply blur effect to the entire frame
    blurred_frame = cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)

    # Create an inverted mask to preserve the person (assuming 0 represents person)
    shrunken_person_only_mask = shrink_mask(mask,3)
    cv2.imshow('shrunken_mask',shrunken_person_only_mask)
    bg_only_mask = cv2.bitwise_not(shrunken_person_only_mask)

    # Combine blurred and unblurred parts using bitwise AND
    person_only_frame = cv2.bitwise_and(frame, frame, mask=bg_only_mask)
    cv2.imshow('person_only_frame',person_only_frame)

    outer_inner_bg_frame = cv2.bitwise_and(frame,frame, mask=shrunken_person_only_mask)
    cv2.imshow('outer_inner_bg_frame',outer_inner_bg_frame)

    mask_of_outer_inner_bg_frame = cv2.inRange(outer_inner_bg_frame,0,255)

    cv2.imshow('mask_of_outer_inner_bg_frame',mask_of_outer_inner_bg_frame)

    blurred_outer_inner_bg_frame = cv2.GaussianBlur(outer_inner_bg_frame, (17, 17), 0)

    cv2.imshow('blurred_outer_inner_bg_frame',blurred_outer_inner_bg_frame)

    blurred_mask_of_outer_inner_bg_frame = cv2.GaussianBlur(mask_of_outer_inner_bg_frame, (kernel_size, kernel_size), 0)

    cv2.imshow('blurred_mask_of_outer_inner_bg_frame',blurred_mask_of_outer_inner_bg_frame)

    output_image = cv2.bitwise_and(frame, frame, mask=mask_of_outer_inner_bg_frame)
    cv2.imshow('output_image_one',output_image)
    output_image_2 = cv2.bitwise_and(blurred_outer_inner_bg_frame,blurred_outer_inner_bg_frame, mask=mask)
    cv2.imshow('output_image_two',output_image_2)

    # output_image = cv2.bitwise_or(blurred_bg_person_frame, blurred_frame, mask=mask_of_outer_inner_bg_frame)  # Apply blurred parts
    return output_image + output_image_2
    # return output_image


def main():
    input_image = os.path.join('input','input-kid.png')
    frame = cv2.imread(input_image)
   
    segmenter = segmentation.init_segmenter(running_mode='image')
    result = segmentation.get_segmented_frame(frame,segmenter)
    mask = result.category_mask
    mask = mask.numpy_view()

    mask_eroded = expand_mask(mask)
    blurred_bg = get_bg_only(frame,mask_eroded)
    person_only = get_person_only(frame,mask_eroded)
    blurred_bg = blur_person_bg(person_only,mask)

    cv2.imshow('Original',frame)
    cv2.imshow('Result',mask)
    cv2.imshow('mask_eroded',mask_eroded)
    cv2.imshow('blurred_bg',blurred_bg)
    cv2.imshow('person_only',person_only)
    cv2.imshow('blurred_bg',blurred_bg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
```