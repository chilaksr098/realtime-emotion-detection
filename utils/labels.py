"""
Emotion labels mapping for FER2013 dataset.
"""

# FER2013 emotion labels
emotion_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# Alias for backward compatibility
EMOTION_LABELS = emotion_labels

# Color mapping for visualization (BGR format for OpenCV)
EMOTION_COLORS = {
    0: (0, 0, 255),      # Red for Angry
    1: (0, 128, 0),      # Green for Disgust
    2: (128, 0, 128),    # Purple for Fear
    3: (0, 255, 255),    # Yellow for Happy
    4: (255, 0, 0),      # Blue for Sad
    5: (0, 165, 255),    # Orange for Surprise
    6: (128, 128, 128)   # Gray for Neutral
}


def get_emotion_label(emotion_id: int) -> str:
    """
    Get emotion label string from emotion ID.
    
    Args:
        emotion_id: Emotion class ID (0-6)
    
    Returns:
        Emotion label string
    """
    return emotion_labels.get(emotion_id, 'Unknown')


def get_emotion_color(emotion_id: int) -> tuple:
    """
    Get color for emotion visualization.
    
    Args:
        emotion_id: Emotion class ID (0-6)
    
    Returns:
        BGR color tuple
    """
    return EMOTION_COLORS.get(emotion_id, (255, 255, 255))


def get_all_labels() -> list:
    """
    Get list of all emotion labels.
    
    Returns:
        List of emotion label strings
    """
    return [emotion_labels[i] for i in range(len(emotion_labels))]

