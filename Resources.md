# About 
This is the place I put my resources, I have no prior background in image processing and python opencv,
Here where I stashed, any links I found usefull for me.

# Keywords & terms I don't understand
- morphological operations
- Gaussian blur
- segmentation confidence

# Links 
- https://prince-canuma.medium.com/how-to-do-image-segmentation-in-minutes-b49e15fa19f0
- https://www.linkedin.com/pulse/classical-image-segmentation-using-thresholding-g-her-w-adhane
- https://towardsdatascience.com/smoothing-semantic-segmentation-edges-8b9240052904
- https://pyimagesearch.com/2020/09/28/image-segmentation-with-mask-r-cnn-grabcut-and-opencv/
- https://stackoverflow.com/questions/37409811/smoothing-edges-of-a-binary-image

## Alpha blending
- https://stackoverflow.com/questions/76358834/png-transparency-with-opencv-in-python
- https://www.geeksforgeeks.org/opencv-alpha-blending-and-masking-of-images
- https://learnopencv.com/alpha-blending-using-opencv-cpp-python
- https://docs.opencv.org/3.4/d5/dc4/tutorial_adding_images.html
- https://note.nkmk.me/en/python-opencv-numpy-alpha-blend-mask/

# Replace video audio example 
```py
import ffmpeg
def replace_audio(video_path,audio_path):
    output_path = os.path.join('output','final.mp4')
    video = ffmpeg.input(video_path)
    audio = ffmpeg.input(audio_path)
    video_duration = ffmpeg.probe(video_path)['format']['duration']

    # Trim or pad the audio to match the video duration
    audio = audio.filter('adelay', '{}|{}'.format(video_duration, video_duration))

    process = ffmpeg.output(video, audio, output_path, vcodec='copy', acodec='aac', strict='experimental')
    process.run()
```