"""
Real-time emotion detection using webcam with MobileNetV2.
Fully optimized for performance with Grad-CAM visualization support.
"""

import cv2
import numpy as np
import sys
import os
import time
from collections import deque
import tensorflow as tf

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Lambda, Layer
from utils.preprocess import preprocess_image, preprocess_for_mobilenet
from utils.labels import get_emotion_label, get_emotion_color, get_all_labels
from utils.gradcam import GradCAM
from utils.analytics import EmotionAnalytics, PredictionSmoother
from utils.face_utils import preprocess_face_for_emotion, assess_face_quality


class GrayscaleToRGB(Layer):
    """Custom layer to convert grayscale (1 channel) to RGB (3 channels)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, inputs):
        return tf.repeat(inputs, 3, axis=-1)
    
    def get_config(self):
        return super().get_config()


class EmotionDetector:
    """
    Optimized real-time emotion detection from webcam feed.
    Supports Grad-CAM visualization and FPS tracking.
    """
    
    def __init__(self, model_path: str, cascade_path: str, camera_id: int = 0):
        """
        Initialize emotion detector.
        
        Args:
            model_path: Path to trained model (.h5 file)
            cascade_path: Path to Haar Cascade XML file
            camera_id: Camera device ID (0 for default webcam)
        """
        # Load model
        print(f"Loading model from {model_path}...")
        try:
            # Enable unsafe deserialization for Lambda layers
            keras.config.enable_unsafe_deserialization()
            
            # Try to load the model directly first
            try:
                self.model = load_model(model_path, safe_mode=False, compile=False)
                print("✓ Model loaded successfully!")
            except (ValueError, NotImplementedError) as e:
                # If Lambda layer fails, rebuild architecture and load weights
                print("  Lambda layer deserialization failed, rebuilding architecture...")
                from tensorflow.keras.applications import MobileNetV2
                from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
                from tensorflow.keras.models import Model
                
                # Build the same architecture as training
                input_shape = (224, 224, 1)
                num_classes = 7
                
                input_layer = Input(shape=input_shape)
                x = GrayscaleToRGB()(input_layer)  # Use custom layer instead of Lambda
                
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
                self.model = Model(input_layer, outputs, name='mobilenetv2_emotion')
                
                # Try to load weights from the .h5 file
                # Note: This may not work if the file only contains the full model, not just weights
                try:
                    import h5py
                    with h5py.File(model_path, 'r') as f:
                        if 'model_weights' in f:
                            self.model.load_weights(model_path, by_name=True)
                            print("✓ Model weights loaded successfully!")
                        else:
                            raise ValueError("Model file does not contain weights in expected format")
                except Exception as weight_error:
                    raise RuntimeError(f"Could not load model or weights. Original error: {e}, Weight loading error: {weight_error}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
        
        # Load face cascade
        print(f"Loading face cascade from {cascade_path}...")
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load cascade from {cascade_path}")
        print("✓ Face cascade loaded successfully!")
        
        # Initialize Grad-CAM (lazy loading - only when needed)
        self.gradcam = None
        self.gradcam_enabled = False
        
        # Initialize webcam
        print(f"Opening webcam (device {camera_id})...")
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open webcam (device {camera_id})")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✓ Webcam opened successfully!")
        
        # Image processing settings
        self.img_size = (224, 224)  # MobileNetV2 input size
        self.emotion_labels = get_all_labels()
        
        # FPS tracking
        self.fps_queue = deque(maxlen=30)  # Track last 30 frames
        self.fps = 0.0
        
        # Face detection settings (improved)
        self.face_scale_factor = 1.05  # More sensitive (was 1.1)
        self.face_min_neighbors = 4  # More sensitive (was 5)
        self.face_min_size = (40, 40)  # Smaller minimum size for better detection
        
        # Processing optimization: resize frame for faster face detection
        self.detection_scale = 0.5  # Process at 50% scale for face detection
        
        # Initialize analytics and smoothing
        self.analytics = EmotionAnalytics(history_size=2000)
        self.smoother = PredictionSmoother(window_size=5, confidence_threshold=0.2)  # Smaller window, lower threshold
        
        # Statistics display
        self.show_stats = False
        self.show_debug = False  # Show raw probabilities for debugging
        self.stats_update_interval = 1.0  # Update stats every second
        self.last_stats_update = 0
        
        # Accuracy improvements
        self.min_confidence_threshold = 0.25  # Minimum confidence to show prediction (lowered for better detection)
        self.use_face_preprocessing = False  # Disabled by default (can cause issues)
        self.use_test_time_augmentation = False  # Disabled by default (slower, can cause bias)
        self.min_face_quality = 0.3  # Lowered minimum face quality score
        self.show_low_confidence = True  # Show predictions even if low confidence
        
        print("\n" + "="*70)
        print("Real-time Emotion Detection Ready!")
        print("="*70)
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 'g' to toggle Grad-CAM visualization")
        print("  - Press 's' to toggle statistics display")
        print("  - Press 'e' to export session data")
        print("  - Press 't' to toggle test-time augmentation")
        print("  - Press 'p' to toggle face preprocessing")
        print("  - Press 'r' to reset smoother (if stuck)")
        print("  - Press 'd' to toggle debug mode (show raw probabilities)")
        print("  - Press '+'/'-' to adjust confidence threshold")
        print("="*70)
        print("Accuracy Improvements Enabled:")
        print(f"  ✓ Face preprocessing: {self.use_face_preprocessing}")
        print(f"  ✓ Test-time augmentation: {self.use_test_time_augmentation}")
        print(f"  ✓ Min confidence threshold: {self.min_confidence_threshold:.1%}")
        print(f"  ✓ Min face quality: {self.min_face_quality:.1%}")
        print("="*70 + "\n")
    
    def _initialize_gradcam(self):
        """Lazy initialization of Grad-CAM (only when needed)."""
        if self.gradcam is None:
            print("Initializing Grad-CAM...")
            try:
                self.gradcam = GradCAM(self.model)
                print("✓ Grad-CAM initialized!")
            except Exception as e:
                print(f"⚠ Warning: Failed to initialize Grad-CAM: {e}")
                return False
        return True
    
    def detect_faces(self, frame: np.ndarray) -> list:
        """
        Detect faces in frame (optimized with downscaling and improved settings).
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            List of face rectangles (x, y, w, h) in original frame coordinates
        """
        # Convert to grayscale (only for face detection)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply histogram equalization for better face detection in varying lighting
        gray = cv2.equalizeHist(gray)
        
        # Downscale for faster face detection
        small_gray = cv2.resize(gray, None, fx=self.detection_scale, fy=self.detection_scale)
        
        # Detect faces in downscaled image with improved parameters
        faces = self.face_cascade.detectMultiScale(
            small_gray,
            scaleFactor=self.face_scale_factor,
            minNeighbors=self.face_min_neighbors,
            minSize=(int(self.face_min_size[0] * self.detection_scale),
                    int(self.face_min_size[1] * self.detection_scale)),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Scale face coordinates back to original frame size
        faces = [(int(x / self.detection_scale), int(y / self.detection_scale),
                 int(w / self.detection_scale), int(h / self.detection_scale))
                for (x, y, w, h) in faces]
        
        # Filter out very small faces
        faces = [(x, y, w, h) for (x, y, w, h) in faces if w >= self.face_min_size[0] and h >= self.face_min_size[1]]
        
        return faces
    
    def detect_emotion(self, face_roi: np.ndarray) -> tuple:
        """
        Detect emotion from face region with improved preprocessing.
        
        Args:
            face_roi: Face region image (BGR format)
        
        Returns:
            Tuple of (emotion_id, confidence, probabilities)
        """
        # Check face quality first (but be lenient)
        try:
            quality_score, is_good_quality = assess_face_quality(face_roi)
            # Only reject if quality is very poor
            if quality_score < 0.2:  # Very strict threshold for rejection
                neutral_probs = np.zeros(7)
                neutral_probs[6] = 0.3  # Neutral with low confidence
                return 6, 0.3, neutral_probs
        except:
            # If quality check fails, continue anyway
            pass
        
        # Use improved preprocessing if enabled
        if self.use_face_preprocessing:
            processed, _ = preprocess_face_for_emotion(
                face_roi,
                target_size=self.img_size,
                apply_alignment=True,
                apply_enhancement=True,
                apply_square_crop=True
            )
            # Add batch dimension
            processed = np.expand_dims(processed, axis=0)
        else:
            # Fallback to simple preprocessing
            if len(face_roi.shape) == 3:
                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_roi
            
            resized = cv2.resize(gray, self.img_size, interpolation=cv2.INTER_CUBIC)
            normalized = resized.astype('float32') / 255.0
            processed = np.expand_dims(normalized, axis=0)
            processed = np.expand_dims(processed, axis=-1)
        
        # Test-Time Augmentation (TTA) for better accuracy
        if self.use_test_time_augmentation:
            predictions_list = []
            
            # Original
            pred = self.model.predict(processed, verbose=0)
            predictions_list.append(pred[0])
            
            # Horizontal flip
            if len(processed.shape) == 4:
                flipped = np.flip(processed, axis=2)
                pred_flipped = self.model.predict(flipped, verbose=0)
                predictions_list.append(pred_flipped[0])
            
            # Average predictions
            predictions = np.mean(predictions_list, axis=0)
        else:
            predictions = self.model.predict(processed, verbose=0)[0]
        
        emotion_id = np.argmax(predictions)
        confidence = float(predictions[emotion_id])
        
        # Check if prediction is reasonable (not too biased)
        # If one emotion dominates too much, it might be a model bias
        sorted_probs = np.sort(predictions)[::-1]
        top2_ratio = sorted_probs[0] / (sorted_probs[1] + 1e-6)  # Ratio of top to second
        
        # If top emotion is way too dominant and confidence is low, might be bias
        if top2_ratio > 3.0 and confidence < 0.4:
            # Use top 2 emotions weighted average
            top2_indices = np.argsort(predictions)[-2:][::-1]
            top2_probs = predictions[top2_indices]
            # Weighted average
            emotion_id = top2_indices[0] if top2_probs[0] > 0.4 else top2_indices[1]
            confidence = float(predictions[emotion_id])
        
        # Don't force neutral - show what model predicts, but indicate if low confidence
        return emotion_id, confidence, predictions
    
    def draw_face_info(self, frame: np.ndarray, face_rect: tuple,
                         emotion_id: int, confidence: float, 
                      probabilities: np.ndarray = None) -> np.ndarray:
        """
        Draw face bounding box, emotion label, and confidence.
        
        Args:
            frame: Video frame
            face_rect: Face rectangle (x, y, w, h)
            emotion_id: Detected emotion ID
            confidence: Prediction confidence
            probabilities: All emotion probabilities (optional)
        
        Returns:
            Frame with drawn information
        """
        x, y, w, h = face_rect
        
        # Get emotion color
        color = get_emotion_color(emotion_id)
        emotion_label = get_emotion_label(emotion_id)
        
        # Draw face bounding box (thicker for visibility)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw emotion label and confidence
        label_text = f"{emotion_label}: {confidence:.1%}"
        label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Background rectangle for text
        cv2.rectangle(frame, (x, y - label_size[1] - 10),
                     (x + label_size[0], y), color, -1)
        
        # Text
        cv2.putText(frame, label_text, (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def draw_fps(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw FPS counter on frame.
        
        Args:
            frame: Video frame
        
        Returns:
            Frame with FPS counter
        """
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame
    
    def draw_gradcam_info(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw Grad-CAM status indicator.
        
        Args:
            frame: Video frame
        
        Returns:
            Frame with Grad-CAM status
        """
        status_text = "Grad-CAM: ON" if self.gradcam_enabled else "Grad-CAM: OFF (Press 'g')"
        color = (0, 255, 0) if self.gradcam_enabled else (128, 128, 128)
        cv2.putText(frame, status_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
    
    def draw_statistics(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw statistics overlay on frame.
        
        Args:
            frame: Video frame
        
        Returns:
            Frame with statistics overlay
        """
        if not self.show_stats:
            return frame
        
        height, width = frame.shape[:2]
        stats_y = 90
        line_height = 25
        
        # Get statistics
        distribution = self.analytics.get_emotion_distribution()
        percentages = self.analytics.get_emotion_percentages()
        total = sum(distribution.values())
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 85), (280, 85 + 8 * line_height + 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw title
        cv2.putText(frame, "Statistics:", (15, stats_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        stats_y += line_height
        
        # Draw total predictions
        cv2.putText(frame, f"Total: {total}", (15, stats_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        stats_y += line_height
        
        # Draw top 5 emotions
        sorted_emotions = sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:5]
        for emotion, count in sorted_emotions:
            if count > 0:
                pct = percentages[emotion]
                color = get_emotion_color(get_all_labels().index(emotion))
                text = f"{emotion[:8]}: {pct:.1f}%"
                cv2.putText(frame, text, (15, stats_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                stats_y += line_height
        
        return frame
    
    def update_fps(self):
        """Update FPS calculation."""
        current_time = time.time()
        self.fps_queue.append(current_time)
        
        if len(self.fps_queue) > 1:
            time_diff = self.fps_queue[-1] - self.fps_queue[0]
            if time_diff > 0:
                self.fps = (len(self.fps_queue) - 1) / time_diff
    
    def run(self):
        """
        Run real-time emotion detection with optimizations.
        """
        print("Starting real-time emotion detection...")
        print("Press 'q' to quit, 'g' to toggle Grad-CAM\n")
        
        frame_count = 0
        last_gradcam_time = 0
        gradcam_cooldown = 0.5  # Update Grad-CAM every 0.5 seconds for performance
        
        try:
            while True:
                start_time = time.time()
                
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠ Failed to read frame")
                    break
                
                # Update FPS
                self.update_fps()
                
                # Detect faces (optimized with downscaling)
                faces = self.detect_faces(frame)
                
                # Process each detected face
                for (x, y, w, h) in faces:
                    # Extract face ROI (use original frame, not downscaled)
                    # Add padding for better face context
                    padding = 20
                    x_pad = max(0, x - padding)
                    y_pad = max(0, y - padding)
                    w_pad = min(frame.shape[1] - x_pad, w + 2 * padding)
                    h_pad = min(frame.shape[0] - y_pad, h + 2 * padding)
                    face_roi = frame[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
                    
                    # Detect emotion with improved preprocessing
                    raw_emotion_id, raw_confidence, probabilities = self.detect_emotion(face_roi)
                    
                    # Always show prediction, but indicate confidence level
                    # Apply temporal smoothing (but reset if stuck on one emotion)
                    emotion_id, confidence = self.smoother.smooth(raw_emotion_id, raw_confidence)
                    
                    # Check if smoother is stuck (all predictions are the same)
                    if len(self.smoother.prediction_window) >= 3:
                        recent_emotions = list(self.smoother.prediction_window)[-3:]
                        if len(set(recent_emotions)) == 1 and recent_emotions[0] == 4:  # Stuck on Sad
                            # Reset smoother if stuck on Sad
                            if raw_emotion_id != 4:  # If new prediction is different
                                self.smoother.reset()
                                emotion_id, confidence = raw_emotion_id, raw_confidence
                    
                    # Track in analytics
                    self.analytics.add_prediction(emotion_id, confidence)
                    
                    # Draw debug info if enabled
                    if self.show_debug:
                        debug_y = y + h + 20
                        emotion_labels = get_all_labels()
                        for i, (label, prob) in enumerate(zip(emotion_labels, probabilities)):
                            if prob > 0.1:  # Only show if > 10%
                                color = get_emotion_color(i) if i == emotion_id else (128, 128, 128)
                                text = f"{label}: {prob:.2%}"
                                cv2.putText(frame, text, (x, debug_y + i * 20),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    # Draw face bounding box and emotion info
                    # Use different color/style for low confidence
                    if confidence < self.min_confidence_threshold:
                        # Draw with dashed/different style for low confidence
                        color = get_emotion_color(emotion_id)
                        # Draw dashed rectangle
                        for i in range(0, w, 10):
                            cv2.line(frame, (x + i, y), (x + min(i + 5, w), y), color, 2)
                            cv2.line(frame, (x + i, y + h), (x + min(i + 5, w), y + h), color, 2)
                        for i in range(0, h, 10):
                            cv2.line(frame, (x, y + i), (x, y + min(i + 5, h)), color, 2)
                            cv2.line(frame, (x + w, y + i), (x + w, y + min(i + 5, h)), color, 2)
                        
                        # Show with "?" to indicate uncertainty
                        emotion_label = get_emotion_label(emotion_id)
                        label_text = f"{emotion_label}?: {confidence:.1%}"
                        label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x, y - label_size[1] - 10),
                                     (x + label_size[0], y), (128, 128, 128), -1)
                        cv2.putText(frame, label_text, (x, y - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                    else:
                        # Normal drawing for confident predictions
                        frame = self.draw_face_info(frame, (x, y, w, h),
                                                   emotion_id, confidence, probabilities)
                    
                    # Apply Grad-CAM if enabled
                    if self.gradcam_enabled:
                        current_time = time.time()
                        # Throttle Grad-CAM updates for performance
                        if current_time - last_gradcam_time > gradcam_cooldown:
                            if self._initialize_gradcam() and self.gradcam is not None:
                                try:
                                    # Preprocess face ROI for Grad-CAM (grayscale 1 channel)
                                    if len(face_roi.shape) == 3:
                                        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                                    else:
                                        gray_face = face_roi
                                    
                                    resized_face = cv2.resize(gray_face, self.img_size, interpolation=cv2.INTER_CUBIC)
                                    normalized_face = resized_face.astype('float32') / 255.0
                                    processed_face = np.expand_dims(normalized_face, axis=0)
                                    processed_face = np.expand_dims(processed_face, axis=-1)
                                    
                                    # Get Grad-CAM visualization
                                    _, overlaid_face, _ = self.gradcam.visualize(
                                        processed_face, face_roi, alpha=0.4
                                    )
                                    
                                    # Replace face region with Grad-CAM overlay
                                    frame[y:y+h, x:x+w] = cv2.resize(
                                        overlaid_face, (w, h), interpolation=cv2.INTER_CUBIC
                                    )
                                    
                                    last_gradcam_time = current_time
                                except Exception as e:
                                    print(f"⚠ Grad-CAM error: {e}")
                
                # Draw FPS counter
                frame = self.draw_fps(frame)
                
                # Draw Grad-CAM status
                frame = self.draw_gradcam_info(frame)
                
                # Draw statistics if enabled
                frame = self.draw_statistics(frame)
                
                # Display frame
                cv2.imshow('Emotion Detection - Real-time', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nExiting...")
                    break
                elif key == ord('g'):
                    self.gradcam_enabled = not self.gradcam_enabled
                    if self.gradcam_enabled:
                        print("✓ Grad-CAM enabled")
                    else:
                        print("✓ Grad-CAM disabled")
                elif key == ord('s'):
                    self.show_stats = not self.show_stats
                    if self.show_stats:
                        print("✓ Statistics display enabled")
                    else:
                        print("✓ Statistics display disabled")
                elif key == ord('e'):
                    # Export session data
                    try:
                        csv_path = self.analytics.export_to_csv()
                        summary_path = self.analytics.export_summary()
                        print(f"✓ Session data exported:")
                        print(f"  - CSV: {csv_path}")
                        print(f"  - Summary: {summary_path}")
                        print("\n" + self.analytics.get_statistics_summary())
                    except Exception as e:
                        print(f"⚠ Error exporting data: {e}")
                elif key == ord('t'):
                    # Toggle test-time augmentation
                    self.use_test_time_augmentation = not self.use_test_time_augmentation
                    status = "enabled" if self.use_test_time_augmentation else "disabled"
                    print(f"✓ Test-time augmentation {status}")
                elif key == ord('p'):
                    # Toggle face preprocessing
                    self.use_face_preprocessing = not self.use_face_preprocessing
                    status = "enabled" if self.use_face_preprocessing else "disabled"
                    print(f"✓ Face preprocessing {status}")
                elif key == ord('r'):
                    # Reset smoother (useful if stuck)
                    self.smoother.reset()
                    print("✓ Prediction smoother reset")
                elif key == ord('d'):
                    # Toggle debug mode
                    self.show_debug = not self.show_debug
                    status = "enabled" if self.show_debug else "disabled"
                    print(f"✓ Debug mode {status}")
                elif key == ord('+') or key == ord('='):
                    # Increase confidence threshold
                    self.min_confidence_threshold = min(0.9, self.min_confidence_threshold + 0.05)
                    print(f"✓ Confidence threshold: {self.min_confidence_threshold:.1%}")
                elif key == ord('-') or key == ord('_'):
                    # Decrease confidence threshold
                    self.min_confidence_threshold = max(0.1, self.min_confidence_threshold - 0.05)
                    print(f"✓ Confidence threshold: {self.min_confidence_threshold:.1%}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        except Exception as e:
            print(f"\n⚠ Error during execution: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Cleanup
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("\nCleaning up...")
        
        # Print final statistics
        if len(self.analytics.emotion_history) > 0:
            print("\n" + self.analytics.get_statistics_summary())
            
            # Auto-export session data
            try:
                csv_path = self.analytics.export_to_csv()
                summary_path = self.analytics.export_summary()
                print(f"\n✓ Session data auto-exported:")
                print(f"  - CSV: {csv_path}")
                print(f"  - Summary: {summary_path}")
            except Exception as e:
                print(f"⚠ Error auto-exporting data: {e}")
        
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("✓ Cleanup complete")
        print(f"Total frames processed: {len(self.analytics.emotion_history)}")


def main():
    """
    Main function to run real-time emotion detection.
    """
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    
    # Paths
    model_path = os.path.join(base_dir, 'model', 'mobilenet_emotion_model.h5')
    cascade_path = os.path.join(base_dir, 'haarcascade', 'haarcascade_frontalface_default.xml')
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at {model_path}")
        print("Please train the model first using notebooks/train_model.ipynb")
        return 1
    
    if not os.path.exists(cascade_path):
        print(f"❌ Error: Cascade file not found at {cascade_path}")
        print("Please download haarcascade_frontalface_default.xml from OpenCV repository")
        print("Or copy it from your OpenCV installation to the haarcascade/ directory")
        return 1
    
    # Camera device ID (0 = default webcam, iPhone Continuity Camera shows as device 0)
    camera_id = 0
    
    # Initialize and run detector
    try:
        detector = EmotionDetector(model_path, cascade_path, camera_id=camera_id)
        detector.run()
        return 0
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
