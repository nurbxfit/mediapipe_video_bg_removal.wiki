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
