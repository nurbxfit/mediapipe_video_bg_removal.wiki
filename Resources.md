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

- https://copyprogramming.com/howto/compositing-images-by-blurred-mask-in-numpy

- https://youtu.be/xSzsD4kXhRw

# other useful
- https://www.kdnuggets.com/2021/10/real-time-image-segmentation-5-lines-code.html
- https://pixellib.readthedocs.io/en/latest/change_video_bg.html
- https://medium.com/@codetrade/pixellib-a-python-library-for-easy-image-segmentation-ea9ebf784c8e
- https://www.codetrade.io/blog/how-to-perform-image-segmentation-with-pixellib/

# Replace video audio example 
we can define seperate function to read the final video and add audio to it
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
or we can stich it during the output process
```py
def create_output_process(destination_path, width, height, frame_rate=24, audio_file_path=None):
    os.makedirs(destination_path, exist_ok=True)
    output_file_path = os.path.join(destination_path, 'output.mp4')

    ffmpeg_input = ffmpeg.input('pipe:', format='rawvideo', pix_fmt='rgba', s='{}x{}'.format(width, height))

    if audio_file_path:
        ffmpeg_audio_input = ffmpeg.input(audio_file_path)
        output_process = (
            ffmpeg.concat(ffmpeg_input, ffmpeg_audio_input, v=1, a=1)
            .output(output_file_path, vcodec='libx264', pix_fmt='yuv420p', r=frame_rate, acodec='aac', strict='experimental')
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )
    else:
        output_process = (
            ffmpeg_input
            .output(output_file_path, vcodec='libx264', pix_fmt='yuv420p', r=frame_rate, acodec='aac', strict='experimental')
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )

    return output_process
```