"""
Automated training script that handles dataset download and model training.
Run this to train the model automatically.
"""

import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.preprocess import load_fer2013_data
from utils.labels import get_all_labels

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

def check_dataset():
    """Check if dataset exists and is valid."""
    csv_path = 'data/fer2013.csv'
    if os.path.exists(csv_path):
        size = os.path.getsize(csv_path)
        if size > 1000:  # At least 1KB
            return True
    return False

def main():
    print("="*70)
    print("Automated Emotion Detection Model Training")
    print("="*70)
    
    # Check dataset
    if not check_dataset():
        print("\n❌ Dataset not found!")
        print("\nPlease download FER2013 dataset:")
        print("1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
        print("2. Download fer2013.csv")
        print("3. Place it in the 'data/' directory")
        print("\nOr use Kaggle API:")
        print("  kaggle datasets download -d msambare/fer2013 -p data/")
        print("  unzip data/fer2013.zip -d data/")
        return
    
    print("\n✓ Dataset found!")
    print("\nStep 1: Loading and preprocessing dataset...")
    print("-" * 70)
    
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_fer2013_data(
            csv_path='data/fer2013.csv',
            img_size=(224, 224),
            data_dir='data',
            auto_download=False
        )
        print(f"✓ Dataset loaded successfully!")
        
        # If validation set is empty, split training data
        if len(X_val) == 0:
            print("\n⚠ No validation set found. Splitting training data (80/20)...")
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, 
                test_size=0.2, 
                random_state=42, 
                stratify=np.argmax(y_train, axis=1)
            )
            print(f"✓ Split complete:")
            print(f"  - Training: {X_train.shape[0]} samples")
            print(f"  - Validation: {X_val.shape[0]} samples")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nStep 2: Computing class weights for balanced training...")
    print("-" * 70)
    
    # Compute class weights to handle imbalanced dataset
    y_train_classes = np.argmax(y_train, axis=1)
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train_classes),
        y=y_train_classes
    )
    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    
    print("✓ Class weights computed:")
    emotion_labels = get_all_labels()
    for i, label in enumerate(emotion_labels):
        print(f"  {label}: {class_weight_dict[i]:.3f}")
    
    print("\nStep 3: Building MobileNetV2 model...")
    print("-" * 70)
    
    # Build model
    input_shape = (224, 224, 1)
    num_classes = 7
    
    input_layer = Input(shape=input_shape)
    x = Lambda(lambda img: tf.repeat(img, 3, axis=-1))(input_layer)
    
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3),
        alpha=1.0
    )
    base_model.trainable = False  # Start with frozen base
    
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu', name='fc1')(x)  # Increased from 128
    x = Dropout(0.5, name='dropout1')(x)
    x = Dense(128, activation='relu', name='fc2')(x)  # Additional layer
    x = Dropout(0.3, name='dropout2')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(input_layer, outputs, name='mobilenetv2_emotion')
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✓ Model built successfully!")
    print(f"  Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    print("\nStep 4: Setting up enhanced data augmentation...")
    print("-" * 70)
    
    # Enhanced data augmentation for better generalization
    train_datagen = ImageDataGenerator(
        rotation_range=25,  # Increased from 20
        zoom_range=0.2,  # Increased from 0.15
        brightness_range=[0.7, 1.3],  # Wider range
        horizontal_flip=True,
        width_shift_range=0.15,  # Increased from 0.1
        height_shift_range=0.15,  # Increased from 0.1
        shear_range=0.1,  # Added shear transformation
        channel_shift_range=0.1,  # Added channel shift
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator()
    
    batch_size = 32
    train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=batch_size, shuffle=False)
    
    print("✓ Data generators created!")
    
    print("\nStep 5: Setting up training callbacks...")
    print("-" * 70)
    
    os.makedirs('model', exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            'model/mobilenet_emotion_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    print("✓ Callbacks configured!")
    
    print("\nStep 6: Phase 1 - Training with frozen base (20 epochs)...")
    print("-" * 70)
    print("⚠ Training in progress...\n")
    
    epochs_phase1 = 20
    
    history1 = model.fit(
        train_generator,
        steps_per_epoch=len(train_generator),
        epochs=epochs_phase1,
        validation_data=val_generator,
        validation_steps=len(val_generator),
        callbacks=callbacks,
        class_weight=class_weight_dict,  # Use class weights
        verbose=1
    )
    
    print("\nStep 7: Phase 2 - Fine-tuning (unfreezing last 30 layers)...")
    print("-" * 70)
    
    # Unfreeze last 30 layers for fine-tuning
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30
    
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=0.0001),  # Lower LR for fine-tuning
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable_count = sum([tf.size(w).numpy() for w in model.trainable_weights])
    total_count = sum([tf.size(w).numpy() for w in model.weights])
    
    print(f"✓ Fine-tuning setup complete!")
    print(f"  Trainable parameters: {trainable_count:,} / {total_count:,}")
    print(f"  Fine-tuning from layer {fine_tune_at} onwards")
    print("\n⚠ Fine-tuning in progress...\n")
    
    epochs_phase2 = 30
    
    history2 = model.fit(
        train_generator,
        steps_per_epoch=len(train_generator),
        epochs=epochs_phase2,
        validation_data=val_generator,
        validation_steps=len(val_generator),
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1,
        initial_epoch=epochs_phase1
    )
    
    # Combine histories
    history = {
        'loss': history1.history['loss'] + history2.history['loss'],
        'val_loss': history1.history['val_loss'] + history2.history['val_loss'],
        'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
        'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy']
    }
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    
    # Evaluate
    print("\nStep 8: Evaluating on test set...")
    print("-" * 70)
    
    test_datagen = ImageDataGenerator()
    test_generator = test_datagen.flow(X_test, y_test, batch_size=batch_size, shuffle=False)
    
    test_loss, test_accuracy = model.evaluate(test_generator, steps=len(test_generator), verbose=1)
    print(f"\n✓ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"✓ Test Loss: {test_loss:.4f}")
    
    # Generate predictions
    y_pred = model.predict(test_generator, steps=len(test_generator), verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    emotion_labels = get_all_labels()
    
    print("\n" + "="*70)
    print("Classification Report")
    print("="*70)
    print(classification_report(y_true_classes, y_pred_classes, 
                              target_names=emotion_labels, digits=4))
    
    print("\n" + "="*70)
    print("✅ Model saved to: model/mobilenet_emotion_model.h5")
    print("="*70)
    print("\nYou can now run real-time detection:")
    print("  python realtime/realtime_emotion.py")

if __name__ == "__main__":
    main()

