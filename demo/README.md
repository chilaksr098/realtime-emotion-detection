# Demo Directory

Place your demo GIF here and name it `demo.gif` for it to appear in the main README.

## Creating a Demo GIF

You can create a demo GIF using tools like:
- **Screen Recording**: Use QuickTime (Mac) or OBS Studio
- **GIF Conversion**: Use online tools or `ffmpeg`:
  ```bash
  ffmpeg -i screen_recording.mov -vf "fps=10,scale=640:-1" demo.gif
  ```

The demo should showcase:
- Real-time face detection
- Emotion prediction
- FPS counter
- Grad-CAM visualization (optional)

