"""
Analytics Dashboard for Emotion Detection.
Visualizes emotion detection statistics and trends.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import glob
from typing import Optional, List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.labels import get_all_labels, get_emotion_color

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (14, 8)


class AnalyticsDashboard:
    """
    Dashboard for visualizing emotion detection analytics.
    """
    
    def __init__(self, session_file: Optional[str] = None):
        """
        Initialize dashboard.
        
        Args:
            session_file: Path to session CSV file (optional)
        """
        self.session_file = session_file
        self.df = None
        
        if session_file and os.path.exists(session_file):
            self.load_session(session_file)
    
    def load_session(self, filepath: str):
        """Load session data from CSV file."""
        self.df = pd.read_csv(filepath)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.session_file = filepath
        print(f"✓ Loaded session data: {len(self.df)} predictions")
    
    def plot_emotion_distribution(self, save_path: Optional[str] = None):
        """Plot emotion distribution pie chart."""
        if self.df is None:
            print("❌ No data loaded. Please load a session file first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Pie chart
        emotion_counts = self.df['emotion'].value_counts()
        colors = [get_emotion_color(get_all_labels().index(emotion))[::-1]  # BGR to RGB
                 for emotion in emotion_counts.index]
        colors_normalized = [(r/255, g/255, b/255) for r, g, b in colors]
        
        ax1.pie(emotion_counts.values, labels=emotion_counts.index, autopct='%1.1f%%',
                colors=colors_normalized, startangle=90)
        ax1.set_title('Emotion Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        emotion_counts.plot(kind='bar', ax=ax2, color=colors_normalized)
        ax2.set_title('Emotion Counts', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Emotion', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def plot_confidence_over_time(self, save_path: Optional[str] = None):
        """Plot confidence scores over time."""
        if self.df is None:
            print("❌ No data loaded. Please load a session file first.")
            return
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot confidence over time
        ax.plot(self.df['timestamp'], self.df['confidence'], alpha=0.6, linewidth=1)
        ax.axhline(y=self.df['confidence'].mean(), color='r', linestyle='--', 
                  label=f'Average: {self.df["confidence"].mean():.2%}')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Confidence', fontsize=12)
        ax.set_title('Confidence Over Time', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def plot_emotion_timeline(self, window_seconds: int = 60, save_path: Optional[str] = None):
        """Plot emotion timeline with time windows."""
        if self.df is None:
            print("❌ No data loaded. Please load a session file first.")
            return
        
        # Aggregate by time window
        self.df['time_window'] = self.df['timestamp'].dt.floor(f'{window_seconds}S')
        timeline = self.df.groupby(['time_window', 'emotion']).size().unstack(fill_value=0)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Stacked area chart
        colors = [get_emotion_color(get_all_labels().index(emotion))[::-1]  # BGR to RGB
                 for emotion in timeline.columns]
        colors_normalized = [(r/255, g/255, b/255) for r, g, b in colors]
        
        ax.stackplot(timeline.index, *[timeline[emotion] for emotion in timeline.columns],
                    labels=timeline.columns, colors=colors_normalized, alpha=0.7)
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'Emotion Timeline (Window: {window_seconds}s)', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def plot_confidence_by_emotion(self, save_path: Optional[str] = None):
        """Plot confidence distribution by emotion."""
        if self.df is None:
            print("❌ No data loaded. Please load a session file first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Box plot
        emotions = self.df['emotion'].unique()
        data = [self.df[self.df['emotion'] == emotion]['confidence'].values 
                for emotion in emotions]
        colors = [get_emotion_color(get_all_labels().index(emotion))[::-1]  # BGR to RGB
                 for emotion in emotions]
        colors_normalized = [(r/255, g/255, b/255) for r, g, b in colors]
        
        bp = ax1.boxplot(data, labels=emotions, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors_normalized):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax1.set_ylabel('Confidence', fontsize=12)
        ax1.set_title('Confidence Distribution by Emotion', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Average confidence bar chart
        avg_conf = self.df.groupby('emotion')['confidence'].mean().sort_values(ascending=False)
        colors_avg = [get_emotion_color(get_all_labels().index(emotion))[::-1]  # BGR to RGB
                     for emotion in avg_conf.index]
        colors_avg_normalized = [(r/255, g/255, b/255) for r, g, b in colors_avg]
        
        ax2.bar(avg_conf.index, avg_conf.values, color=colors_avg_normalized, alpha=0.7)
        ax2.set_ylabel('Average Confidence', fontsize=12)
        ax2.set_title('Average Confidence by Emotion', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def generate_full_report(self, output_dir: str = "dashboard_output"):
        """Generate a full analytics report with all visualizations."""
        if self.df is None:
            print("❌ No data loaded. Please load a session file first.")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nGenerating analytics report in '{output_dir}'...")
        print("-" * 70)
        
        # Generate all plots
        self.plot_emotion_distribution(os.path.join(output_dir, "emotion_distribution.png"))
        self.plot_confidence_over_time(os.path.join(output_dir, "confidence_over_time.png"))
        self.plot_emotion_timeline(60, os.path.join(output_dir, "emotion_timeline.png"))
        self.plot_confidence_by_emotion(os.path.join(output_dir, "confidence_by_emotion.png"))
        
        # Generate summary statistics
        summary = {
            'total_predictions': len(self.df),
            'session_duration_seconds': (self.df['timestamp'].max() - self.df['timestamp'].min()).total_seconds(),
            'average_confidence': float(self.df['confidence'].mean()),
            'emotion_distribution': self.df['emotion'].value_counts().to_dict(),
            'emotion_percentages': (self.df['emotion'].value_counts(normalize=True) * 100).to_dict(),
            'emotion_average_confidence': self.df.groupby('emotion')['confidence'].mean().to_dict()
        }
        
        summary_path = os.path.join(output_dir, "summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        print(f"✓ Summary saved to {summary_path}")
        print("\n" + "=" * 70)
        print("Analytics Report Complete!")
        print("=" * 70)
        print(f"\nFiles saved in '{output_dir}':")
        print("  - emotion_distribution.png")
        print("  - confidence_over_time.png")
        print("  - emotion_timeline.png")
        print("  - confidence_by_emotion.png")
        print("  - summary.json")


def list_sessions(sessions_dir: str = "sessions") -> List[str]:
    """List available session files."""
    if not os.path.exists(sessions_dir):
        return []
    
    csv_files = glob.glob(os.path.join(sessions_dir, "emotion_session_*.csv"))
    return sorted(csv_files, reverse=True)  # Most recent first


def main():
    """Main function to run the dashboard."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Emotion Detection Analytics Dashboard")
    parser.add_argument("--session", type=str, help="Path to session CSV file")
    parser.add_argument("--list", action="store_true", help="List available sessions")
    parser.add_argument("--latest", action="store_true", help="Use latest session")
    parser.add_argument("--output", type=str, default="dashboard_output", 
                       help="Output directory for reports")
    
    args = parser.parse_args()
    
    if args.list:
        sessions = list_sessions()
        if sessions:
            print("Available sessions:")
            for i, session in enumerate(sessions[:10], 1):  # Show last 10
                filename = os.path.basename(session)
                print(f"  {i}. {filename}")
        else:
            print("No sessions found in 'sessions/' directory")
        return
    
    # Determine session file
    session_file = args.session
    if args.latest or session_file is None:
        sessions = list_sessions()
        if sessions:
            session_file = sessions[0]
            print(f"Using latest session: {os.path.basename(session_file)}")
        else:
            print("❌ No sessions found. Please run real-time detection first.")
            return
    
    if not os.path.exists(session_file):
        print(f"❌ Session file not found: {session_file}")
        return
    
    # Create dashboard and generate report
    dashboard = AnalyticsDashboard(session_file)
    dashboard.generate_full_report(args.output)


if __name__ == "__main__":
    main()

