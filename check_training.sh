#!/bin/bash
# Quick script to check training progress

echo "=========================================="
echo "📊 Training Progress Check"
echo "=========================================="
echo ""

# Check if process is running
if ps aux | grep -q "[t]rain_automated.py"; then
    echo "✅ Training is RUNNING"
    echo ""
    
    # Get current step from log
    CURRENT_STEP=$(tail -1 training.log | grep -oE '[0-9]+/898' | cut -d'/' -f1)
    TOTAL_STEPS=898
    
    if [ ! -z "$CURRENT_STEP" ]; then
        PERCENT=$((CURRENT_STEP * 100 / TOTAL_STEPS))
        REMAINING=$((TOTAL_STEPS - CURRENT_STEP))
        echo "📈 Current Epoch Progress:"
        echo "   Step: $CURRENT_STEP / $TOTAL_STEPS ($PERCENT%)"
        echo "   Remaining in epoch: ~$((REMAINING * 115 / 1000)) seconds"
        echo ""
    fi
    
    # Get latest metrics
    echo "📊 Latest Metrics:"
    tail -1 training.log | grep -oE 'accuracy: [0-9.]+ - loss: [0-9.]+' | head -1
    echo ""
    
    # Estimate time remaining
    echo "⏱️  Estimated Time Remaining:"
    echo "   Current epoch: ~1-2 minutes"
    echo "   Full training (20-30 epochs): ~30-60 minutes"
    echo ""
    
else
    echo "❌ Training is NOT running"
    echo ""
fi

# Check if model exists
if [ -f "model/mobilenet_emotion_model.h5" ]; then
    echo "✅ Model file exists!"
    ls -lh model/mobilenet_emotion_model.h5
else
    echo "⏳ Model not saved yet (will be saved after first epoch completes)"
fi

echo ""
echo "=========================================="
echo "💡 Quick Commands:"
echo "   Watch live: tail -f training.log"
echo "   Check status: ./check_training.sh"
echo "   Stop training: pkill -f train_automated.py"
echo "=========================================="

