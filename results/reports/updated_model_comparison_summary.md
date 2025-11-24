
# Updated Model Performance Comparison Report

## Generation Time
2025-11-18 17:08:40

## 🏆 Best Performing Models

### Overall Best: LightGBM (Optimized)
- **AUC Score**: 0.7376
- **Accuracy**: 0.6824
- **F1 Score**: 0.6885

### Best by Metrics:
- **Best AUC**: LightGBM (Optimized) (0.7376)
- **Best Accuracy**: LightGBM (Optimized) (0.6824)
- **Best F1 Score**: LightGBM (Optimized) (0.6885)

## 📊 Model Rankings

### By AUC Score:
1. LightGBM (Optimized)
2. DIN
3. DCN V2
4. LightGBM
5. LightGBM (Original)
6. Logistic Regression

### By Accuracy:
1. LightGBM (Optimized)
2. DIN
3. LightGBM
4. LightGBM (Original)
5. DCN V2
6. Logistic Regression

### By F1 Score:
1. LightGBM (Optimized)
2. DIN
3. LightGBM
4. LightGBM (Original)
5. DCN V2
6. Logistic Regression

## 🎯 Key Insights

### LightGBM Optimization Impact:
- **Original AUC**: 0.6841
- **Optimized AUC**: 0.7376
- **AUC Improvement**: 0.0535
- **Optimization Success**: LightGBM is now the best performing model!

### Hyperparameters Used:
- n_estimators: 200
- learning_rate: 0.1
- max_depth: 11
- num_leaves: 255
- objective: binary
- metric: auc
- boosting_type: gbdt
- random_state: 42
- verbose: -1

### Cross-Validation Results:
- **Mean AUC**: 0.7376
- **Std AUC**: 0.0007
- **Folds**: 5

## 📈 Performance Summary

All models evaluated with consistent methodology. The optimized LightGBM model 
demonstrates significant improvement over the original configuration, achieving 
the highest AUC score among all tested models.

---
*Report generated with optimized LightGBM hyperparameter tuning results*
