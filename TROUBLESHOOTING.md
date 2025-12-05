# 🔧 Troubleshooting Guide

## Common Issues and Solutions

### Issue: Model keeps predicting "Sad" all the time

**Possible Causes:**
1. Model bias towards Sad class
2. Smoothing getting stuck
3. Preprocessing making faces look sad

**Solutions:**
1. **Reset the smoother**: Press 'r' to reset if stuck
2. **Disable preprocessing**: Press 'p' to toggle face preprocessing off
3. **Check debug mode**: Press 'd' to see raw probabilities
4. **Lower threshold**: Press '-' to lower confidence threshold
5. **Check lighting**: Ensure good, even lighting on your face

### Issue: No predictions shown (blank)

**Possible Causes:**
1. Confidence threshold too high
2. Face quality too low
3. Face not detected

**Solutions:**
1. **Lower threshold**: Press '-' to decrease confidence threshold (default is 25%)
2. **Check face detection**: Make sure your face is clearly visible
3. **Improve lighting**: Better lighting = better detection
4. **Face the camera**: Look directly at the camera

### Issue: Predictions are inaccurate

**Solutions:**
1. **Enable preprocessing**: Press 'p' to toggle (might help or hurt)
2. **Enable TTA**: Press 't' to toggle test-time augmentation
3. **Adjust threshold**: Use '+'/'-' to find the right balance
4. **Check debug mode**: Press 'd' to see what model is actually predicting
5. **Retrain model**: Run `python train_automated.py` for better model

## Quick Fixes

### If stuck on one emotion:
1. Press 'r' to reset smoother
2. Press 'p' to toggle preprocessing
3. Make a clear expression change
4. Check debug mode ('d') to see raw predictions

### If no predictions:
1. Press '-' to lower threshold
2. Improve lighting
3. Move closer to camera
4. Face camera directly

### To see what's happening:
1. Press 'd' for debug mode (shows all probabilities)
2. Press 's' for statistics (shows emotion distribution)
3. Check console output for warnings

## Recommended Settings

### For Best Accuracy:
- Confidence threshold: 0.25-0.35 (press '-' to lower, '+' to raise)
- Face preprocessing: OFF (press 'p' to toggle)
- TTA: OFF (press 't' to toggle) - slower but sometimes more accurate
- Debug mode: ON (press 'd') - to see what's happening

### For Most Predictions:
- Confidence threshold: 0.15-0.25 (very lenient)
- Face preprocessing: OFF
- TTA: OFF
- Show all predictions (even low confidence)

## Debug Mode

Press 'd' to enable debug mode. This shows:
- All emotion probabilities (>10%)
- Which emotion is selected
- Raw model outputs

This helps you see if:
- Model is biased (one emotion always high)
- Confidence is too low
- Smoothing is working correctly

## Model Retraining

If accuracy is consistently poor, consider retraining:

```bash
python train_automated.py
```

This will:
- Use class balancing
- Apply fine-tuning
- Use better augmentation
- Expected: 53-58% accuracy (up from 48%)

## Still Having Issues?

1. **Check model file**: Make sure `model/mobilenet_emotion_model.h5` exists
2. **Check camera**: Test with `python test_model.py` on a static image
3. **Check lighting**: Very important for accuracy
4. **Check face size**: Face should be at least 100x100 pixels
5. **Try different expressions**: Make clear, obvious expressions

