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