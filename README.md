# Missing Data Imputation with Maximum Likelihood Estimation (MLE)

## 📋 Project Overview
This project demonstrates the application of Maximum Likelihood Estimation (MLE) for handling missing data in the Titanic dataset. The analysis follows a structured approach to identify missing data patterns, understand the missingness mechanisms, and implement appropriate imputation techniques.

**Student Details**:
- **Name**: Thirunarayanan M
- **Register Number**: 22BDS0342
- **Course**: Exploratory Data Analysis

## 🎯 Objectives
1. **Visualize** missing data patterns using appropriate visualizations
2. **Analyze** the mechanism of missingness (MCAR, MAR, MNAR)
3. **Implement** MLE-based imputation using IterativeImputer
4. **Evaluate** the effectiveness of the imputation approach

## 📊 Dataset
The analysis uses the **Titanic dataset** from the seaborn library, containing information about 891 passengers including:
- Demographic details (age, gender)
- Travel information (passenger class, fare, embarkment)
- Survival status

**Missing Data Overview**:
- `deck`: 77.2% missing
- `age`: 19.9% missing  
- `embarked`: 0.2% missing
- `embark_town`: 0.2% missing

## 🔍 Methodology

### 1. Missing Data Visualization
Created comprehensive visualizations to understand the pattern and extent of missing data:

![Missing Data Visualization](https://raw.githubusercontent.com/Thiru-TN/CSI3025-Missing-Data-Imputation-with-Maximum-Likelihood-Estimation/main/missing-data-imputation-mle/outputs/figures/missing_data_visualization.png)

*Left: Percentage of missing values by variable | Right: Pattern of missing data across observations*

### 2. Missingness Mechanism Analysis
**Hypothesis Testing for Age Variable**:
- **Chi-square test** revealed significant relationship (p < 0.05) between missing age data and passenger class
- **Class-wise missing percentages**:
  - Class 1: 15.6% missing ages
  - Class 2: 21.5% missing ages  
  - Class 3: 25.2% missing ages
- **Conclusion**: Missing at Random (MAR) - missingness related to observed variable (passenger class)

### 3. MLE Imputation Implementation
Used **Multiple Imputation by Chained Equations (MICE)** through `IterativeImputer`:
- **Predictor variables**: pclass, sibsp, parch, fare
- **Target variable**: age
- **Iterations**: 10
- **Random state**: 42 for reproducibility

**Results**:
- Missing values before imputation: 177
- Missing values after imputation: 0
- Mean age: 29.70 (original) → 29.73 (imputed)

![Age Distribution Comparison](https://raw.githubusercontent.com/Thiru-TN/CSI3025-Missing-Data-Imputation-with-Maximum-Likelihood-Estimation/main/missing-data-imputation-mle/outputs/figures/age_distribution_comparison.png)

*Comparison of age distribution before and after MLE imputation*

## 💡 Key Findings

### Strengths of MLE Approach
- ✅ **Preserves relationships**: Maintains correlations between age and other variables
- ✅ **Realistic imputations**: Values are contextually appropriate based on passenger characteristics  
- ✅ **Statistical robustness**: Provides unbiased estimates under MAR assumption
- ✅ **Distribution maintenance**: Overall age distribution remains consistent

### Limitations
- ⚠️ **Cabin data**: 77.2% missing - likely MNAR, not suitable for MLE imputation
- ⚠️ **Assumption dependent**: Relies on MAR assumption being correct
- ⚠️ **Computational intensity**: More complex than simple imputation methods

## 🛠️ Technical Implementation

### Dependencies
```python
pandas
numpy
seaborn
matplotlib
scikit-learn
scipy
```

### Project Structure
```
missing-data-imputation-mle/
├── src/
│   └── mle_imputation_analysis.py
├── outputs/
│   ├── figures/
│   │   ├── missing_data_visualization.png
│   │   └── age_distribution_comparison.png
│   └── data/
│       └── titanic_imputed.csv
└── README.md
```

### How to Run
```bash
# Navigate to project directory
cd missing-data-imputation-mle

# Run the analysis
python src/mle_imputation_analysis.py
```

## 📈 Results and Impact
The MLE imputation successfully:
- Handled 19.9% missing data in age variable
- Maintained statistical properties of the dataset
- Enabled complete-case analysis for downstream tasks
- Provided more accurate results than simple imputation methods

## 🎓 Academic Contribution
This project demonstrates practical application of:
- Missing data theory (MCAR, MAR, MNAR)
- Statistical hypothesis testing
- Maximum Likelihood Estimation
- Data imputation techniques
- Exploratory data analysis best practices

## 📝 Conclusion
The MLE-based approach using IterativeImputer proved effective for handling MAR data in the Titanic dataset. While it successfully addressed age missingness, alternative approaches would be needed for MNAR variables like cabin information. The implementation provides a robust framework for missing data handling in real-world datasets.

---

*LAB DA-2 - 22BDS0342 - Thirunarayanan M*
