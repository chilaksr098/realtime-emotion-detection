"""
GradCAM implementation for MobileNetV2 emotion detection model visualization.
Ready for use on both static images and real-time webcam frames.
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for MobileNetV2 model interpretability.
    Works with both static images and real-time webcam frames.
    """
    
    def __init__(self, model: keras.Model, layer_name: str = None):
        """
        Initialize GradCAM for MobileNetV2.
        
        Args:
            model: Trained Keras model (MobileNetV2-based)
            layer_name: Name of the convolutional layer to visualize
                       If None, uses the last convolutional layer from MobileNetV2 base
        """
        self.model = model
        self.layer_name = layer_name
        
        if layer_name is None:
            # Find the last convolutional layer in MobileNetV2 base
            # MobileNetV2 uses SeparableConv2D layers
            for layer in reversed(self.model.layers):
                if isinstance(layer, (keras.layers.Conv2D, keras.layers.SeparableConv2D, 
                                     keras.layers.DepthwiseConv2D)):
                    # Skip Lambda layers (grayscale to RGB conversion)
                    if 'lambda' not in layer.name.lower():
                        self.layer_name = layer.name
                        break
        
        if self.layer_name is None:
            raise ValueError("No convolutional layer found in the model")
        
        # Create model that outputs the feature maps and predictions
        try:
            self.grad_model = keras.Model(
                inputs=[self.model.inputs],
                outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
            )
        except Exception as e:
            raise ValueError(f"Could not create GradCAM model. Layer '{self.layer_name}' not found. Error: {e}")
    
    def make_gradcam_heatmap(self, img_array: np.ndarray, pred_index: int = None) -> np.ndarray:
        """
        Generate GradCAM heatmap for an image.
        
        Args:
            img_array: Preprocessed image array
            pred_index: Class index to generate heatmap for (None = top prediction)
        
        Returns:
            Heatmap array
        """
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]
        
        # Compute gradients of the output with respect to the feature maps
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Pool gradients over spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the feature maps by the gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Overlay heatmap on original image.
        Ready for both static images and real-time webcam frames.
        
        Args:
            img: Original image (BGR format from OpenCV)
            heatmap: GradCAM heatmap (2D array)
            alpha: Transparency factor for heatmap overlay (0.0-1.0)
        
        Returns:
            Image with overlaid heatmap (BGR format, ready for display)
        """
        # Ensure heatmap is 2D
        if len(heatmap.shape) > 2:
            heatmap = np.squeeze(heatmap)
        
        # Resize heatmap to match image size
        if img.shape[:2] != heatmap.shape[:2]:
            heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        # Normalize heatmap to [0, 255] and convert to uint8
        heatmap = np.uint8(255 * heatmap)
        
        # Apply colormap (JET for red-hot visualization)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Convert image to BGR if grayscale
        if len(img.shape) == 2:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = img.copy()
        
        # Overlay heatmap on image
        superimposed_img = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_colored, alpha, 0)
        
        return superimposed_img
    
    def visualize(self, img_array: np.ndarray, original_img: np.ndarray = None, alpha: float = 0.4) -> tuple:
        """
        Generate and overlay GradCAM visualization.
        Ready for both static images and real-time webcam frames.
        
        Args:
            img_array: Preprocessed image array for model input (1, 224, 224, 3)
            original_img: Original image for overlay (BGR format)
                         If None, reconstructs from preprocessed image
            alpha: Transparency factor for heatmap overlay (0.0-1.0)
        
        Returns:
            Tuple of (heatmap, overlaid_image, (pred_index, confidence))
            - heatmap: 2D numpy array
            - overlaid_image: BGR image with heatmap overlay (ready for cv2.imshow)
            - (pred_index, confidence): Prediction class index and confidence score
        """
        # Get prediction
        predictions = self.model.predict(img_array, verbose=0)
        pred_index = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_index])
        
        # Generate heatmap
        heatmap = self.make_gradcam_heatmap(img_array, pred_index)
        
        # Prepare original image for overlay
        if original_img is None:
            # Reconstruct from preprocessed image (convert RGB back to BGR for OpenCV)
            # Preprocessed image is (1, 224, 224, 3) normalized [0, 1]
            vis_img = (img_array[0] * 255).astype(np.uint8)
            # Convert RGB to BGR for OpenCV display
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        else:
            vis_img = original_img.copy()
        
        # Overlay heatmap
        overlaid = self.overlay_heatmap(vis_img, heatmap, alpha=alpha)
        
        return heatmap, overlaid, (pred_index, confidence)
    
    
    def get_heatmap_overlay(self, img_array: np.ndarray, original_img: np.ndarray = None, 
                           alpha: float = 0.4) -> np.ndarray:
        """
        Get overlayed heatmap image directly.
        Convenience function for real-time use.
        
        Args:
            img_array: Preprocessed image array for model input (1, 224, 224, 3)
            original_img: Original image for overlay (BGR format)
            alpha: Transparency factor for heatmap overlay
        
        Returns:
            Image with overlaid heatmap (BGR format, ready for display)
        """
        _, overlaid, _ = self.visualize(img_array, original_img)
        return overlaid

