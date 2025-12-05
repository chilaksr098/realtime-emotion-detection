# 🚀 Quick Start Guide

## ✅ Setup Complete!

Everything is ready to go:

- ✅ Virtual environment created and activated
- ✅ All dependencies installed
- ✅ Haar Cascade downloaded
- ✅ Jupyter Notebook server running

## 📓 Access Your Training Notebook

**Jupyter Notebook is running at:**
```
http://localhost:8888/?token=11dfe8173329c01fb20bacb5b096e987b698385c9a103528
```

### Option 1: Open in Browser
1. Copy the URL above
2. Paste it into your browser
3. Navigate to `notebooks/train_model.ipynb`
4. Run all cells (Cell → Run All)

### Option 2: Open Directly
The notebook should open automatically, or click:
- `notebooks/` folder
- `train_model.ipynb`

## 🎯 What Happens Next

1. **First Cell**: Downloads FER2013 dataset automatically (if needed)
2. **Data Loading**: Processes images to 224×224 for MobileNetV2
3. **Training**: Trains the model (2-4 hours on CPU)
4. **Model Saved**: Automatically saves to `model/mobilenet_emotion_model.h5`

## 🎥 After Training

Once training is complete, run:
```bash
cd /Users/sasi.chi/emotion_detection
source venv/bin/activate
python realtime/realtime_emotion.py
```

## 🛑 Stop Jupyter

When done, press `Ctrl+C` in the terminal or close the browser tab.

---

**Happy Training! 🎭**

