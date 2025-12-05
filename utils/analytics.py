"""
Analytics and statistics module for emotion detection.
Provides functions for tracking, analyzing, and visualizing emotion data.
"""

import numpy as np
import pandas as pd
from collections import defaultdict, deque
from datetime import datetime
import json
import os
from typing import Dict, List, Tuple, Optional
from utils.labels import get_emotion_label, get_all_labels


class EmotionAnalytics:
    """
    Tracks and analyzes emotion detection data over time.
    """
    
    def __init__(self, history_size: int = 1000):
        """
        Initialize analytics tracker.
        
        Args:
            history_size: Maximum number of predictions to keep in memory
        """
        self.history_size = history_size
        self.emotion_history = deque(maxlen=history_size)
        self.confidence_history = deque(maxlen=history_size)
        self.timestamp_history = deque(maxlen=history_size)
        self.session_start = datetime.now()
        self.session_id = self.session_start.strftime("%Y%m%d_%H%M%S")
        
    def add_prediction(self, emotion_id: int, confidence: float, timestamp: Optional[datetime] = None):
        """
        Add a new emotion prediction to the history.
        
        Args:
            emotion_id: Detected emotion ID (0-6)
            confidence: Prediction confidence (0-1)
            timestamp: Timestamp of prediction (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        self.emotion_history.append(emotion_id)
        self.confidence_history.append(confidence)
        self.timestamp_history.append(timestamp)
    
    def get_emotion_distribution(self) -> Dict[str, int]:
        """
        Get distribution of detected emotions.
        
        Returns:
            Dictionary mapping emotion names to counts
        """
        if not self.emotion_history:
            return {label: 0 for label in get_all_labels()}
        
        counts = defaultdict(int)
        for emotion_id in self.emotion_history:
            label = get_emotion_label(emotion_id)
            counts[label] += 1
        
        # Ensure all emotions are in the dict
        for i, label in enumerate(get_all_labels()):
            if label not in counts:
                counts[label] = 0
        
        return dict(counts)
    
    def get_emotion_percentages(self) -> Dict[str, float]:
        """
        Get percentage distribution of detected emotions.
        
        Returns:
            Dictionary mapping emotion names to percentages
        """
        distribution = self.get_emotion_distribution()
        total = sum(distribution.values())
        
        if total == 0:
            return {label: 0.0 for label in get_all_labels()}
        
        return {label: (count / total) * 100 for label, count in distribution.items()}
    
    def get_average_confidence(self) -> float:
        """
        Get average confidence across all predictions.
        
        Returns:
            Average confidence (0-1)
        """
        if not self.confidence_history:
            return 0.0
        return np.mean(list(self.confidence_history))
    
    def get_emotion_average_confidence(self) -> Dict[str, float]:
        """
        Get average confidence per emotion.
        
        Returns:
            Dictionary mapping emotion names to average confidence
        """
        if not self.emotion_history:
            return {label: 0.0 for label in get_all_labels()}
        
        emotion_confidences = defaultdict(list)
        for emotion_id, confidence in zip(self.emotion_history, self.confidence_history):
            label = get_emotion_label(emotion_id)
            emotion_confidences[label].append(confidence)
        
        # Calculate averages
        averages = {}
        for i, label in enumerate(get_all_labels()):
            if label in emotion_confidences:
                averages[label] = np.mean(emotion_confidences[label])
            else:
                averages[label] = 0.0
        
        return averages
    
    def get_session_duration(self) -> float:
        """
        Get session duration in seconds.
        
        Returns:
            Duration in seconds
        """
        return (datetime.now() - self.session_start).total_seconds()
    
    def get_predictions_per_minute(self) -> float:
        """
        Get average predictions per minute.
        
        Returns:
            Predictions per minute
        """
        duration_minutes = self.get_session_duration() / 60.0
        if duration_minutes == 0:
            return 0.0
        return len(self.emotion_history) / duration_minutes
    
    def get_recent_emotions(self, n: int = 10) -> List[Tuple[str, float, datetime]]:
        """
        Get the most recent n emotion predictions.
        
        Args:
            n: Number of recent predictions to return
        
        Returns:
            List of tuples (emotion_label, confidence, timestamp)
        """
        if not self.emotion_history:
            return []
        
        recent = []
        for i in range(min(n, len(self.emotion_history))):
            idx = len(self.emotion_history) - 1 - i
            emotion_id = self.emotion_history[idx]
            confidence = self.confidence_history[idx]
            timestamp = self.timestamp_history[idx]
            recent.append((get_emotion_label(emotion_id), confidence, timestamp))
        
        return recent
    
    def get_emotion_timeline(self, window_seconds: int = 60) -> pd.DataFrame:
        """
        Get emotion timeline data aggregated by time windows.
        
        Args:
            window_seconds: Time window size in seconds
        
        Returns:
            DataFrame with columns: timestamp, emotion, count, avg_confidence
        """
        if not self.emotion_history:
            return pd.DataFrame(columns=['timestamp', 'emotion', 'count', 'avg_confidence'])
        
        # Create DataFrame
        data = {
            'timestamp': list(self.timestamp_history),
            'emotion': [get_emotion_label(eid) for eid in self.emotion_history],
            'confidence': list(self.confidence_history)
        }
        df = pd.DataFrame(data)
        
        # Round timestamps to window size
        df['time_window'] = df['timestamp'].dt.floor(f'{window_seconds}S')
        
        # Aggregate by time window and emotion
        aggregated = df.groupby(['time_window', 'emotion']).agg({
            'confidence': ['count', 'mean']
        }).reset_index()
        
        aggregated.columns = ['timestamp', 'emotion', 'count', 'avg_confidence']
        
        return aggregated
    
    def export_to_csv(self, filepath: Optional[str] = None) -> str:
        """
        Export emotion history to CSV file.
        
        Args:
            filepath: Path to save CSV (defaults to session-based filename)
        
        Returns:
            Path to saved file
        """
        if filepath is None:
            os.makedirs('sessions', exist_ok=True)
            filepath = f'sessions/emotion_session_{self.session_id}.csv'
        
        data = {
            'timestamp': list(self.timestamp_history),
            'emotion_id': list(self.emotion_history),
            'emotion': [get_emotion_label(eid) for eid in self.emotion_history],
            'confidence': list(self.confidence_history)
        }
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        
        return filepath
    
    def export_summary(self, filepath: Optional[str] = None) -> str:
        """
        Export session summary to JSON file.
        
        Args:
            filepath: Path to save JSON (defaults to session-based filename)
        
        Returns:
            Path to saved file
        """
        if filepath is None:
            os.makedirs('sessions', exist_ok=True)
            filepath = f'sessions/session_summary_{self.session_id}.json'
        
        summary = {
            'session_id': self.session_id,
            'session_start': self.session_start.isoformat(),
            'session_end': datetime.now().isoformat(),
            'duration_seconds': self.get_session_duration(),
            'total_predictions': len(self.emotion_history),
            'predictions_per_minute': self.get_predictions_per_minute(),
            'average_confidence': self.get_average_confidence(),
            'emotion_distribution': self.get_emotion_distribution(),
            'emotion_percentages': self.get_emotion_percentages(),
            'emotion_average_confidence': self.get_emotion_average_confidence()
        }
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return filepath
    
    def get_statistics_summary(self) -> str:
        """
        Get a formatted statistics summary string.
        
        Returns:
            Formatted summary string
        """
        if not self.emotion_history:
            return "No predictions recorded yet."
        
        summary_lines = [
            "=" * 70,
            "Emotion Detection Statistics",
            "=" * 70,
            f"Session Duration: {self.get_session_duration():.1f} seconds",
            f"Total Predictions: {len(self.emotion_history)}",
            f"Predictions/Minute: {self.get_predictions_per_minute():.2f}",
            f"Average Confidence: {self.get_average_confidence():.2%}",
            "",
            "Emotion Distribution:",
            "-" * 70
        ]
        
        distribution = self.get_emotion_distribution()
        percentages = self.get_emotion_percentages()
        avg_conf = self.get_emotion_average_confidence()
        
        for label in get_all_labels():
            count = distribution[label]
            pct = percentages[label]
            conf = avg_conf[label]
            summary_lines.append(f"  {label:12s}: {count:4d} ({pct:5.1f}%) | Avg Confidence: {conf:.2%}")
        
        summary_lines.append("=" * 70)
        
        return "\n".join(summary_lines)
    
    def reset(self):
        """Reset all history data."""
        self.emotion_history.clear()
        self.confidence_history.clear()
        self.timestamp_history.clear()
        self.session_start = datetime.now()
        self.session_id = self.session_start.strftime("%Y%m%d_%H%M%S")


class PredictionSmoother:
    """
    Applies temporal smoothing to emotion predictions for more stable results.
    """
    
    def __init__(self, window_size: int = 5, confidence_threshold: float = 0.3):
        """
        Initialize prediction smoother.
        
        Args:
            window_size: Number of recent predictions to consider
            confidence_threshold: Minimum confidence to update prediction
        """
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.prediction_window = deque(maxlen=window_size)
        self.confidence_window = deque(maxlen=window_size)
    
    def smooth(self, emotion_id: int, confidence: float) -> Tuple[int, float]:
        """
        Apply temporal smoothing to a prediction.
        
        Args:
            emotion_id: Current emotion prediction ID
            confidence: Current prediction confidence
        
        Returns:
            Tuple of (smoothed_emotion_id, smoothed_confidence)
        """
        # Always add to window (be more lenient)
        self.prediction_window.append(emotion_id)
        self.confidence_window.append(confidence)
        
        if not self.prediction_window:
            return emotion_id, confidence
        
        # Use mode (most common) of recent predictions, but with recency weighting
        emotion_counts = {}
        emotion_confidences = {}
        
        # Weight recent predictions more heavily
        for i, (pred, conf) in enumerate(zip(self.prediction_window, self.confidence_window)):
            weight = (i + 1) / len(self.prediction_window)  # More recent = higher weight
            if pred not in emotion_counts:
                emotion_counts[pred] = 0
                emotion_confidences[pred] = []
            emotion_counts[pred] += weight
            emotion_confidences[pred].append(conf)
        
        # Find emotion with highest weighted count
        if emotion_counts:
            best_emotion = max(emotion_counts.keys(), 
                              key=lambda x: emotion_counts[x] * np.mean(emotion_confidences[x]))
            
            # Calculate smoothed confidence as weighted average
            smoothed_confidence = np.mean(emotion_confidences[best_emotion])
            
            return best_emotion, smoothed_confidence
        
        return emotion_id, confidence
    
    def reset(self):
        """Reset smoothing windows."""
        self.prediction_window.clear()
        self.confidence_window.clear()

