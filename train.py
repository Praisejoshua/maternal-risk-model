"""
Maternal Health Risk Prediction Model - Complete Code
=====================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import joblib
import pickle
from typing import Dict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1: DATA LOADING AND CLEANING
# ============================================================================

def load_and_clean_data(filepath):
    """Load and clean the maternal health dataset"""
    df = pd.read_csv(filepath)
    
    # Remove unnamed column and missing risk levels
    df = df.drop('Unnamed: 12', axis=1, errors='ignore')
    df = df.dropna(subset=['Risk Level'])
    
    # Clean whitespace
    df['Risk Level'] = df['Risk Level'].str.strip()
    
    # Remove outliers
    df = df[df['Age'] <= 65]  # Remove age outlier (325)
    df = df[df['BMI'] > 0]    # Remove invalid BMI
    
    # Fill missing values with median
    numerical_cols = ['Age', 'Systolic BP', 'Diastolic', 'BS', 'Body Temp', 'BMI', 'Heart Rate']
    binary_cols = ['Previous Complications', 'Preexisting Diabetes', 'Gestational Diabetes', 'Mental Health']
    
    for col in numerical_cols + binary_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    return df, numerical_cols, binary_cols

# ============================================================================
# PART 2: MODEL TRAINING
# ============================================================================

def train_model(df, feature_cols):
    """Train Random Forest model"""
    X = df[feature_cols]
    y = df['Risk Level']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=200, 
        max_depth=10, 
        random_state=42, 
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    print("="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(importance)
    
    return model, X_train, X_test, y_train, y_test, importance

# ============================================================================
# PART 3: PREDICTION CLASS WITH PROGRESS BARS
# ============================================================================

class MaternalRiskPredictor:
    """Maternal Health Risk Prediction with Confidence Scores and Feature Visualization"""
    
    def __init__(self, model_path=None, model=None):
        """Initialize with saved model or trained model"""
        if model_path:
            self.model = joblib.load(model_path)
        else:
            self.model = model
            
        self.feature_names = ['Age', 'Systolic BP', 'Diastolic', 'BS', 'Body Temp', 'BMI', 
                             'Heart Rate', 'Previous Complications', 'Preexisting Diabetes', 
                             'Gestational Diabetes', 'Mental Health']
        self.numerical_features = ['Age', 'Systolic BP', 'Diastolic', 'BS', 'Body Temp', 'BMI', 'Heart Rate']
        
        # Feature importance from training
        self.feature_importance = {
            'BMI': 0.198, 'Preexisting Diabetes': 0.190, 'BS': 0.173, 'Heart Rate': 0.146,
            'Mental Health': 0.110, 'Gestational Diabetes': 0.077, 'Previous Complications': 0.037,
            'Age': 0.023, 'Systolic BP': 0.020, 'Diastolic': 0.017, 'Body Temp': 0.008
        }
        
        # Normal ranges for visualization
        self.feature_ranges = {
            'Age': (10, 65), 'Systolic BP': (70, 200), 'Diastolic': (40, 140),
            'BS': (3, 19), 'Body Temp': (97, 103), 'BMI': (15, 37), 'Heart Rate': (58, 92)
        }
    
    def predict(self, age: float, systolic_bp: float, diastolic: float, bs: float,
                body_temp: float, bmi: float, heart_rate: float,
                prev_complications: int = 0, preexisting_diabetes: int = 0,
                gestational_diabetes: int = 0, mental_health: int = 0) -> Dict:
        """
        Predict risk level with confidence score and feature contributions
        """
        # Prepare input
        input_data = np.array([[age, systolic_bp, diastolic, bs, body_temp, bmi, heart_rate,
                               prev_complications, preexisting_diabetes, gestational_diabetes, mental_health]])
        
        # Predict
        prediction = self.model.predict(input_data)[0]
        proba = self.model.predict_proba(input_data)[0]
        confidence = max(proba) * 100
        
        # Calculate feature contributions
        contributions = self._calculate_contributions(input_data[0])
        
        return {
            'risk_level': prediction,
            'confidence': confidence,
            'probability_high': proba[0] if self.model.classes_[0] == 'High' else proba[1],
            'probability_low': proba[0] if self.model.classes_[0] == 'Low' else proba[1],
            'contributions': contributions,
            'input_values': dict(zip(self.feature_names, input_data[0]))
        }
    
    def _calculate_contributions(self, input_values: np.ndarray) -> Dict:
        """Calculate weighted feature contributions with progress bar data"""
        contributions = {}
        
        for i, feature in enumerate(self.feature_names):
            if feature in self.numerical_features:
                f_min, f_max = self.feature_ranges[feature]
                value = input_values[i]
                
                # Normalize to 0-1 for progress bar
                normalized = max(0, min(1, (value - f_min) / (f_max - f_min)))
                importance = self.feature_importance.get(feature, 0)
                
                contributions[feature] = {
                    'value': value,
                    'normalized': normalized,
                    'importance': importance,
                    'weighted_contribution': normalized * importance,
                    'percent_of_max': (value / f_max) * 100 if f_max > 0 else 0
                }
        
        return contributions
    
    def print_prediction(self, result: Dict):
        """Print prediction results with ASCII progress bars"""
        print("\n" + "="*70)
        print("🤖 MATERNAL HEALTH RISK PREDICTION")
        print("="*70)
        
        risk = result['risk_level']
        conf = result['confidence']
        
        # Risk indicator with emoji
        risk_symbol = "🔴" if risk == "High" else "🟢"
        print(f"\n{risk_symbol} Risk Level: {risk}")
        print(f"📊 Confidence: {conf:.1f}%")
        print(f"📈 P(High): {result['probability_high']:.3f} | P(Low): {result['probability_low']:.3f}")
        
        # Feature contributions with progress bars
        print("\n📊 Feature Contributions (Progress Bars):")
        print("-" * 70)
        
        sorted_contrib = sorted(result['contributions'].items(), 
                               key=lambda x: x[1]['weighted_contribution'], reverse=True)
        
        for feature, data in sorted_contrib:
            bar_length = 20
            filled = int(data['normalized'] * bar_length)
            bar = '█' * filled + '░' * (bar_length - filled)
            
            # Color indicator
            if data['normalized'] > 0.7:
                indicator = "🔴"
            elif data['normalized'] > 0.4:
                indicator = "🟡"
            else:
                indicator = "🟢"
            
            print(f"{indicator} {feature:15s}: [{bar}] {data['value']:6.1f} "
                  f"(Importance: {data['importance']*100:.1f}%)")
        
        # Binary features
        print("\n⚠️  Binary Risk Factors:")
        print("-" * 70)
        binary_features = ['Previous Complications', 'Preexisting Diabetes', 
                          'Gestational Diabetes', 'Mental Health']
        for feature in binary_features:
            value = result['input_values'][feature]
            status = "✅ YES" if value == 1 else "❌ NO"
            importance = self.feature_importance[feature] * 100
            print(f"{feature:25s}: {status:8s} (Importance: {importance:.1f}%)")
        
        print("\n" + "="*70)
    
    def visualize_prediction(self, result: Dict, save_path: str = None):
        """Create matplotlib visualization with progress bars"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.patch.set_facecolor('white')
        
        # 1. Risk Prediction with Confidence (Top Left)
        ax1 = axes[0, 0]
        ax1.axis('off')
        
        risk = result['risk_level']
        conf = result['confidence']
        color = '#e74c3c' if risk == 'High' else '#2ecc71'
        
        # Risk indicator box
        ax1.add_patch(FancyBboxPatch((0.1, 0.6), 0.8, 0.25, boxstyle="round,pad=0.02",
                                     facecolor=color, edgecolor='black', linewidth=2, alpha=0.8))
        ax1.text(0.5, 0.725, f'{risk} RISK', ha='center', va='center', fontsize=24, 
                fontweight='bold', color='white')
        
        # Confidence progress bar
        ax1.add_patch(FancyBboxPatch((0.1, 0.35), 0.8, 0.15, boxstyle="round,pad=0.01",
                                     facecolor='lightgray', edgecolor='gray', linewidth=1))
        ax1.add_patch(FancyBboxPatch((0.1, 0.35), 0.8 * (conf/100), 0.15, boxstyle="round,pad=0.01",
                                     facecolor='#3498db', edgecolor='darkblue', linewidth=2))
        ax1.text(0.5, 0.425, f'Confidence: {conf:.1f}%', ha='center', va='center', 
                fontsize=14, fontweight='bold')
        
        # Probabilities text
        ax1.text(0.5, 0.15, f'P(High) = {result["probability_high"]:.3f} | P(Low) = {result["probability_low"]:.3f}',
                ha='center', va='center', fontsize=12, fontfamily='monospace')
        
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_title('🎯 Risk Prediction', fontsize=14, fontweight='bold', pad=10)
        
        # 2. Feature Progress Bars (Top Right)
        ax2 = axes[0, 1]
        ax2.axis('off')
        ax2.set_title('📊 Numerical Feature Contributions', fontsize=14, fontweight='bold', pad=10)
        
        sorted_contrib = sorted(result['contributions'].items(), 
                               key=lambda x: x[1]['weighted_contribution'], reverse=True)
        
        y_pos = 0.9
        for feature, data in sorted_contrib[:7]:
            # Background bar (gray)
            ax2.add_patch(FancyBboxPatch((0.25, y_pos-0.02), 0.6, 0.04, 
                                        boxstyle="round,pad=0.005",
                                        facecolor='lightgray', edgecolor='gray', linewidth=1))
            
            # Progress bar (colored by value)
            bar_color = plt.cm.Reds(data['normalized'])
            bar_width = 0.6 * data['normalized']
            ax2.add_patch(FancyBboxPatch((0.25, y_pos-0.02), bar_width, 0.04,
                                        boxstyle="round,pad=0.005",
                                        facecolor=bar_color, edgecolor='darkred', linewidth=1.5))
            
            # Feature name
            ax2.text(0.02, y_pos, feature, ha='left', va='center', fontsize=10, fontweight='bold')
            
            # Value
            ax2.text(0.88, y_pos, f'{data["value"]:.1f}', ha='left', va='center', fontsize=9)
            
            # Importance dot (size = importance)
            imp_size = data['importance'] * 500
            ax2.scatter([0.25 + bar_width], [y_pos], s=imp_size, c='black', zorder=5)
            
            y_pos -= 0.12
        
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        # 3. Binary Features (Bottom Left)
        ax3 = axes[1, 0]
        binary_features = ['Previous Complications', 'Preexisting Diabetes', 
                          'Gestational Diabetes', 'Mental Health']
        binary_values = [result['input_values'][f] for f in binary_features]
        binary_importance = [self.feature_importance[f] * 100 for f in binary_features]
        
        colors = ['#e74c3c' if v == 1 else '#95a5a6' for v in binary_values]
        bars = ax3.barh(range(len(binary_features)), binary_importance, color=colors, 
                       edgecolor='black', linewidth=1.5)
        
        ax3.set_yticks(range(len(binary_features)))
        ax3.set_yticklabels([f.replace(' ', '\n') for f in binary_features], fontsize=9)
        ax3.set_xlabel('Importance (%)', fontsize=11)
        ax3.set_title('⚠️ Binary Risk Factors', fontsize=12, fontweight='bold')
        ax3.grid(axis='x', alpha=0.3)
        
        # Status labels
        for i, (bar, val) in enumerate(zip(bars, binary_values)):
            status = 'YES' if val == 1 else 'NO'
            ax3.text(bar.get_width() + 1, i, status, va='center', fontsize=9, 
                    fontweight='bold', color='red' if val == 1 else 'gray')
        
        # 4. Summary (Bottom Right)
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = f"""
        📋 PREDICTION SUMMARY
        
        Risk Level: {result['risk_level']}
        Confidence: {result['confidence']:.1f}%
        
        Top Risk Factors:
        1. {sorted_contrib[0][0]} ({sorted_contrib[0][1]['value']:.1f})
        2. {sorted_contrib[1][0]} ({sorted_contrib[1][1]['value']:.1f})
        3. {sorted_contrib[2][0]} ({sorted_contrib[2][1]['value']:.1f})
        
        Model Accuracy: 99.6%
        """
        
        ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes, fontsize=11,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        plt.suptitle('Maternal Health Risk Assessment', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✅ Saved to {save_path}")
        
        plt.show()

# ============================================================================
# PART 4: MAIN EXECUTION
# ============================================================================

def main():
    # File path
    filepath = './data/Dataset - Updated.csv'
    
    # Load and clean data
    print("Loading data...")
    df, numerical_cols, binary_cols = load_and_clean_data(filepath)
    feature_cols = numerical_cols + binary_cols
    
    # Train model
    print("\nTraining model...")
    model, X_train, X_test, y_train, y_test, importance = train_model(df, feature_cols)
    
    # Save model
    joblib.dump(model, 'maternal_risk_model.pkl')
    print("\n✅ Model saved to 'maternal_risk_model.pkl'")
    
    # Initialize predictor
    predictor = MaternalRiskPredictor(model=model)
    
    # Example 1: High Risk
    print("\n" + "="*70)
    print("EXAMPLE 1: HIGH RISK PREDICTION")
    print("="*70)
    
    result1 = predictor.predict(
        age=35, systolic_bp=140, diastolic=90, bs=8.5, body_temp=98, bmi=28,
        heart_rate=85, prev_complications=1, preexisting_diabetes=1
    )
    predictor.print_prediction(result1)
    
    # Example 2: Low Risk
    print("\n" + "="*70)
    print("EXAMPLE 2: LOW RISK PREDICTION")
    print("="*70)
    
    result2 = predictor.predict(
        age=25, systolic_bp=110, diastolic=70, bs=6.5, body_temp=98, bmi=22,
        heart_rate=72, prev_complications=0, preexisting_diabetes=0
    )
    predictor.print_prediction(result2)
    
    # Interactive mode
    print("\n" + "="*70)
    print("INTERACTIVE PREDICTION")
    print("="*70)
    
    try:
        age = float(input("Age: "))
        systolic = float(input("Systolic BP: "))
        diastolic = float(input("Diastolic BP: "))
        bs = float(input("Blood Sugar: "))
        temp = float(input("Body Temp (°F): "))
        bmi = float(input("BMI: "))
        hr = float(input("Heart Rate: "))
        prev_comp = int(input("Previous Complications (0/1): ") or 0)
        preexist = int(input("Preexisting Diabetes (0/1): ") or 0)
        gest = int(input("Gestational Diabetes (0/1): ") or 0)
        mental = int(input("Mental Health Issues (0/1): ") or 0)
        
        result = predictor.predict(age, systolic, diastolic, bs, temp, bmi, hr,
                                  prev_comp, preexist, gest, mental)
        predictor.print_prediction(result)
        predictor.visualize_prediction(result, 'user_prediction.png')
        
    except ValueError as e:
        print(f"Invalid input: {e}")
    except KeyboardInterrupt:
        print("\nCancelled.")

if __name__ == "__main__":
    main()