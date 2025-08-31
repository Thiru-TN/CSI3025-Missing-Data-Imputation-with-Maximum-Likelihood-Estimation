"""
MLE - Titanic dataset.
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from scipy import stats
import os

plt.style.use('default')
sns.set_palette("husl")

def create_folders():
    """Create output folders if they don't exist."""
    os.makedirs('../outputs/figures', exist_ok=True)
    os.makedirs('../outputs/data', exist_ok=True)
    print("Output folders created/verified")

def load_data():
    """Load the Titanic dataset."""
    print("Loading Titanic dataset...")
    df = sns.load_dataset('titanic')
    print(f"Dataset shape: {df.shape}")
    return df

def visualize_missing_data(df):
    """Create visualizations to understand missing data patterns."""
    print("\n" + "="*50)
    print("VISUALIZING MISSING DATA")
    print("="*50)
    
    # Missing percentages
    missing_percent = (df.isnull().sum() / len(df)) * 100
    missing_percent = missing_percent[missing_percent > 0].sort_values(ascending=False)
    
    print("Variables with missing values:")
    for var, percent in missing_percent.items():
        print(f"{var}: {percent:.1f}% missing")
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    bars = ax1.bar(missing_percent.index, missing_percent.values, color='lightcoral')
    ax1.set_title('Percentage of Missing Values')
    ax1.set_ylabel('Percentage Missing')
    ax1.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # Heatmap
    missing_matrix = df[missing_percent.index].isnull()
    sns.heatmap(missing_matrix, cbar=False, cmap=['white', 'lightgray'], ax=ax2)
    ax2.set_title('Missing Data Pattern (White = Missing)')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('../outputs/figures/missing_data_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return missing_percent

def analyze_missingness_mechanism(df):
    """Analyze whether missing data is MCAR, MAR, or MNAR."""
    print("\n" + "="*50)
    print("ANALYZING MISSINGNESS MECHANISM")
    print("="*50)
    
    # Age variable
    df = df.copy()
    df['age_missing'] = df['age'].isnull().astype(int)
    
    print("Testing if age missingness relates to passenger class:")
    
    # Cross-tabulation and chi-square test
    crosstab = pd.crosstab(df['age_missing'], df['pclass'])
    chi2, p_value, dof, expected = stats.chi2_contingency(crosstab)
    
    print(f"Chi-square p-value: {p_value:.4f}")
    
    # Percentage missing by class
    missing_by_class = df.groupby('pclass')['age_missing'].mean() * 100
    for pclass, percent in missing_by_class.items():
        print(f"Class {pclass}: {percent:.1f}% missing ages")
    
    # Relationship with fare
    print("\nComparing fares for records with/without age:")
    fare_comparison = df.groupby('age_missing')['fare'].mean()
    print(f"Mean fare when age present: ${fare_comparison[0]:.2f}")
    print(f"Mean fare when age missing: ${fare_comparison[1]:.2f}")
    
    # Hypothesis conclusion
    print("\nConclusion for age variable:")
    if p_value < 0.05:
        print("→ Missing at Random (MAR): Missingness relates to passenger class")
    else:
        print("→ Missing Completely at Random (MCAR)")
    
    return p_value

def perform_mle_imputation(df):
    """Perform MLE-based imputation using IterativeImputer."""
    print("\n" + "="*50)
    print("PERFORMING MLE IMPUTATION")
    print("="*50)
    
    # Numeric variables
    impute_cols = ['age', 'pclass', 'sibsp', 'parch', 'fare']
    impute_df = df[impute_cols].copy()
    
    print("Variables used for imputation:", impute_cols)
    print(f"Missing age values before: {impute_df['age'].isnull().sum()}")
    
    imputer = IterativeImputer(max_iter=10, random_state=42)
    imputed_data = imputer.fit_transform(impute_df)
    
    imputed_df = pd.DataFrame(imputed_data, columns=impute_cols)
    
    print(f"Missing age values after: {imputed_df['age'].isnull().sum()}")
    
    # Compare distributions
    print("\nAge distribution comparison:")
    print(f"Original mean age: {df['age'].mean():.2f}")
    print(f"Imputed mean age: {imputed_df['age'].mean():.2f}")
    
    plt.figure(figsize=(10, 5))
    
    # Original data
    plt.hist(df['age'].dropna(), alpha=0.7, label='Original (non-missing)', 
             bins=20, color='skyblue', edgecolor='black')
    
    # Imputed data
    plt.hist(imputed_df['age'], alpha=0.7, label='After Imputation', 
             bins=20, color='lightcoral', edgecolor='black', histtype='step', linewidth=2)
    
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.title('Age Distribution: Before vs After MLE Imputation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('../outputs/figures/age_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return imputed_df

def main():
    """Main function to run the complete analysis."""
    print("MISSING DATA IMPUTATION ANALYSIS WITH MLE")
    print("Digitial Assignment - 2\nName: Thirunarayanan M\nREGNO: 22BDS0342\n")
    
    # Create output folders first
    create_folders()
    
    df = load_data()
    
    missing_percent = visualize_missing_data(df)
    
    p_value = analyze_missingness_mechanism(df)
    
    imputed_df = perform_mle_imputation(df)
    
    df_combined = df.copy()
    df_combined['age_imputed'] = imputed_df['age']
    df_combined.to_csv('../outputs/data/titanic_imputed.csv', index=False)
    print("\nImputed dataset saved as 'outputs/data/titanic_imputed.csv'")

if __name__ == "__main__":
    main()