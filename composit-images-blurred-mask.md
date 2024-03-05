```python
def run_case_six(frame,new_bg,person_mask):
    frame = cv2.cvtColor(frame,cv2.COLOR_RGBA2RGB)
    new_bg = cv2.cvtColor(new_bg,cv2.COLOR_RGBA2RGB)
    new_bg = cv2.resize(new_bg,(frame.shape[1],frame.shape[0]))
    oval_mask = get_oval_mask(frame)
 
    oval_mask = cv2.blur(oval_mask,(30,30))
    oval_mask = cv2.normalize(oval_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    oval_maskf = (oval_mask/255).astype(np.float64)
    oval_maskf = cv2.merge([oval_maskf,oval_maskf,oval_maskf])

    # apply mask to image1 and inverted  mask to image2
    result = oval_maskf*frame + (1-oval_maskf)*new_bg
    result = result.clip(0,255).astype(np.uint8)

    cv2.imshow('oval_mask',oval_mask)
    cv2.imshow('result',result)
    print(f'oval_mask:{oval_mask.shape}')

    return frame

def get_oval_mask(frame):
    rect_mask = np.zeros_like(frame[:,:,2])
    rect_h, rect_w = rect_mask.shape
    # for video can use axes=(260,340)
    # for out image example axes=(150,210)
    oval_mask=cv2.ellipse(rect_mask, center=(int(rect_w/2),int(rect_h/2) - 30), axes=(150,210),
        angle=0, startAngle=0, endAngle=360, 
        color=(255,255,255), thickness=-1)
    
    cv2.imshow('oval_mask',oval_mask)
    return oval_mask
```

output:
we have an oval with some blurred edges mixing two images.

![image](https://github.com/nurbxfit/py_video_bg_remover/assets/24749830/68fa0f35-511d-47e0-bb59-6b3713613750)

## Google Gemini Explanation: 
```
You're on the right track with your improved approach using element-wise multiplication with maskf * frame. This method allows for smoother compositing by leveraging the intermediate float64 representation. Here's a breakdown of why the two methods differ in terms of image blending:

1. Fixed Threshold with cv2.bitwise_and:

Using cv2.bitwise_and with a uint8 mask creates a sharp transition between the foreground and background.
The mask elements are either 0 (black) or 255 (white).
Pixels corresponding to 0 in maskf in cv2.bitwise_and become completely black in the output, resulting in a hard edge.
2. Smooth Transition with Element-wise Multiplication:

Multiplying maskf (normalized by 255) with frame performs a weighted blending.
Pixel values in the output are proportional to the corresponding values in maskf.
Values closer to 1 allow more of the foreground (frame) to remain, creating a gradual transition.
Values closer to 0 result in more of the background (new_bg) appearing, achieving a smoother blending effect.
Therefore, your improved approach using (maskf * frame).astype(np.uint8) provides a visually smoother compositing due to the weighted blending nature of element-wise multiplication compared to the fixed thresholding of cv2.bitwise_and.

Here are some additional points to consider:

Precision vs. Efficiency: Using float64 calculations can be more precise but computationally less efficient than uint8 operations. If real-time performance is critical, consider optimizing your code by converting back to uint8 earlier in the pipeline after achieving the desired level of precision.
Alternative Blending Techniques: Explore other blending techniques like alpha blending (using the alpha channel) or weighted average for different compositing needs.
Remember to choose the method that best suits your specific requirements based on visual quality, performance, and computational needs.

```