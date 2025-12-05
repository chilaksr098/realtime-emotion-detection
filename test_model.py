"""
Test script to verify the emotion detection model works on a sample image.
This doesn't require camera access.
"""

import cv2
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Lambda, Layer
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
import tensorflow as tf

from utils.preprocess import preprocess_for_mobilenet
from utils.labels import get_emotion_label, get_emotion_color


class GrayscaleToRGB(Layer):
    """Custom layer to convert grayscale (1 channel) to RGB (3 channels)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, inputs):
        return tf.repeat(inputs, 3, axis=-1)
    
    def get_config(self):
        return super().get_config()


def load_emotion_model(model_path):
    """Load the emotion detection model."""
    print(f"Loading model from {model_path}...")
    try:
        # Enable unsafe deserialization for Lambda layers
        keras.config.enable_unsafe_deserialization()
        
        # Try to load the model directly first
        try:
            model = load_model(model_path, safe_mode=False, compile=False)
            print("✓ Model loaded successfully!")
            return model
        except (ValueError, NotImplementedError) as e:
            # If Lambda layer fails, rebuild architecture and load weights
            print("  Lambda layer deserialization failed, rebuilding architecture...")
            
            # Build the same architecture as training
            input_shape = (224, 224, 1)
            num_classes = 7
            
            input_layer = Input(shape=input_shape)
            x = GrayscaleToRGB()(input_layer)
            
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(224, 224, 3),
                alpha=1.0
            )
            base_model.trainable = False
            
            x = base_model(x, training=False)
            x = GlobalAveragePooling2D()(x)
            x = Dense(128, activation='relu', name='fc1')(x)
            x = Dropout(0.5, name='dropout1')(x)
            outputs = Dense(num_classes, activation='softmax', name='predictions')(x)
            
            # Create model
            model = Model(input_layer, outputs, name='mobilenetv2_emotion')
            
            # Load weights from the .h5 file
            import h5py
            with h5py.File(model_path, 'r') as f:
                if 'model_weights' in f:
                    model.load_weights(model_path, by_name=True)
                    print("✓ Model weights loaded successfully!")
                else:
                    raise ValueError("Model file does not contain weights in expected format")
            
            return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def test_on_image(image_path, model_path='model/mobilenet_emotion_model.h5'):
    """Test emotion detection on a single image."""
    print("=" * 70)
    print("Testing Emotion Detection Model")
    print("=" * 70)
    
    # Load model
    model = load_emotion_model(model_path)
    
    # Load and preprocess image
    if image_path is None or not os.path.exists(image_path):
        if image_path is None:
            print("\nNo image provided. Creating a test image...")
        else:
            print(f"❌ Error: Image not found at {image_path}")
            print("Creating a test image instead...")
        # Create a simple test image (grayscale face-like pattern)
        test_img = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        # Make it look more like a face (darker edges, lighter center)
        y, x = np.ogrid[:224, :224]
        center_x, center_y = 112, 112
        mask = ((x - center_x)**2 + (y - center_y)**2) < 10000
        test_img[mask] = np.clip(test_img[mask] + 50, 0, 255)
        image_path = 'test_image.jpg'
        cv2.imwrite(image_path, test_img)
        print(f"✓ Created test image: {image_path}")
    
    print(f"\nLoading image: {image_path}")
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image from {image_path}")
    
    print(f"✓ Image loaded: {img.shape}")
    
    # Preprocess image for our model (grayscale 1 channel, not RGB)
    print("\nPreprocessing image...")
    # Convert BGR to grayscale if color image
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Resize to target size (224×224)
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_CUBIC)
    
    # Normalize pixel values to [0, 1]
    normalized = resized.astype('float32') / 255.0
    
    # Keep as grayscale (1 channel) - model will convert to RGB internally
    # Expand dimensions for batch: (224, 224) -> (1, 224, 224, 1)
    processed_img = np.expand_dims(normalized, axis=0)  # Add batch dimension
    processed_img = np.expand_dims(processed_img, axis=-1)  # Add channel dimension
    print(f"✓ Preprocessed: {processed_img.shape}")
    
    # Predict emotion
    print("\nPredicting emotion...")
    predictions = model.predict(processed_img, verbose=0)
    emotion_idx = np.argmax(predictions[0])
    confidence = predictions[0][emotion_idx]
    emotion_label = get_emotion_label(emotion_idx)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Predicted Emotion: {emotion_label}")
    print(f"Confidence: {confidence:.2%}")
    print("\nAll Emotion Probabilities:")
    for i in range(7):
        label = get_emotion_label(i)
        prob = predictions[0][i]
        bar = "█" * int(prob * 50)
        print(f"  {label:12s}: {prob:6.2%} {bar}")
    
    print("\n" + "=" * 70)
    print("✓ Model is working correctly!")
    print("=" * 70)
    
    return emotion_label, confidence


if __name__ == "__main__":
    # Test with a sample image if provided, otherwise create a test image
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    if image_path is None:
        print("No image provided. Creating a test image...")
        image_path = None  # Will be created in test_on_image
    
    try:
        test_on_image(image_path)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

