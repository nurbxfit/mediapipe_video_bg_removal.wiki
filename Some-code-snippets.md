# Erode a mask
```python
kernel = np.ones((5, 5), np.uint8)
person_mask = cv2.erode(person_mask,kernel)

```

# Create Mask of a png image
```python
overlay_mask = cv2.inRange(overlay,np.array([0,0,0]),np.array([0,0,0]))
cv2.imshow('overlay_mask',overlay_mask)
```

# Create 3 channel mask from png image
```python
# Create a sample single-channel mask
# overlay_mask = np.ones((5, 5), dtype=np.uint8) * 255
overlay_mask = cv2.inRange(overlay,np.array([0,0,0]),np.array([0,0,0]))

# Repeat the mask along the channel dimension to create a 3-channel mask
three_channel_mask = np.repeat(overlay_mask[..., np.newaxis], 3, axis=-1)
```

# Smoothing a mask 
```python
    # create 3 layer mask from a png
    overlay_mask = cv2.inRange(overlay,np.array([0,0,0]),np.array([0,0,0]))
    overlay_mask = np.repeat(overlay_mask[...,np.newaxis],3,axis=-1)
    overlay_mask = np.repeat(overlay_mask, 3, axis=-1)[:, :, :1]  # Keep only one channel

    # smoothing part
    overlay_mask = cv2.blur(overlay_mask,(21,21))
    overlay_mask = cv2.normalize(overlay_mask, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    overlay_maskf = (overlay_mask/255).astype(np.float64)
    overlay_maskf = cv2.merge([overlay_maskf,overlay_maskf,overlay_maskf])
```