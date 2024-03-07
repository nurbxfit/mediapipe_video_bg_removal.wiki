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