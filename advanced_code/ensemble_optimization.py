"""
集成学习优化模块 / Ensemble Learning Optimization Module
结合前三名模型（LightGBM、XGBoost、RandomForest）实现集成学习
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier, StackingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

class EnsembleOptimizer:
    """
    集成学习优化类
    Ensemble Learning Optimization Class
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.base_models = {}
        self.ensemble_models = {}
        self.performance_results = {}
        
    def create_base_models(self):
        """
        创建基础模型 / Create base models
        
        Returns:
            base_models: 基础模型字典
        """
        # LightGBM模型
        lgb_model = lgb.LGBMClassifier(
            objective='binary',
            metric='auc',
            boosting_type='gbdt',
            num_leaves=31,
            learning_rate=0.05,
            feature_fraction=0.9,
            bagging_fraction=0.8,
            bagging_freq=5,
            verbose=-1,
            random_state=self.random_state,
            n_estimators=100
        )
        
        # XGBoost模型
        xgb_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='auc',
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=100,
            random_state=self.random_state,
            verbosity=0
        )
        
        # RandomForest模型
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.base_models = {
            'LightGBM': lgb_model,
            'XGBoost': xgb_model,
            'RandomForest': rf_model
        }
        
        return self.base_models
    
    def create_voting_ensemble(self, voting_type='soft'):
        """
        创建投票集成模型 / Create voting ensemble model
        
        Args:
            voting_type: 投票类型 ('soft' 或 'hard')
            
        Returns:
            voting_classifier: 投票分类器
        """
        if not self.base_models:
            self.create_base_models()
        
        voting_classifier = VotingClassifier(
            estimators=list(self.base_models.items()),
            voting=voting_type,
            n_jobs=-1
        )
        
        return voting_classifier
    
    def create_stacking_ensemble(self, meta_model=None):
        """
        创建堆叠集成模型 / Create stacking ensemble model
        
        Args:
            meta_model: 元学习器（默认为逻辑回归）
            
        Returns:
            stacking_classifier: 堆叠分类器
        """
        if not self.base_models:
            self.create_base_models()
        
        if meta_model is None:
            meta_model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            )
        
        stacking_classifier = StackingClassifier(
            estimators=list(self.base_models.items()),
            final_estimator=meta_model,
            cv=5,
            n_jobs=-1
        )
        
        return stacking_classifier
    
    def create_blending_ensemble(self, blend_ratio=None):
        """
        创建混合集成模型 / Create blending ensemble model
        
        Args:
            blend_ratio: 混合比例（默认为平均权重）
            
        Returns:
            blending_model: 混合模型
        """
        if blend_ratio is None:
            blend_ratio = [1/3, 1/3, 1/3]  # 平均权重
        
        class BlendingEnsemble:
            def __init__(self, models, blend_ratio):
                self.models = models
                self.blend_ratio = np.array(blend_ratio)
                self.blend_ratio = self.blend_ratio / np.sum(self.blend_ratio)
            
            def fit(self, X, y):
                for name, model in self.models.items():
                    model.fit(X, y)
                return self
            
            def predict_proba(self, X):
                predictions = []
                for name, model in self.models.items():
                    pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred)
                
                blended_pred = np.average(predictions, axis=0, weights=self.blend_ratio)
                return np.column_stack([1-blended_pred, blended_pred])
            
            def predict(self, X):
                proba = self.predict_proba(X)[:, 1]
                return (proba > 0.5).astype(int)
        
        if not self.base_models:
            self.create_base_models()
        
        blending_model = BlendingEnsemble(self.base_models, blend_ratio)
        return blending_model
    
    def create_weighted_ensemble(self, weights=None):
        """
        创建加权集成模型 / Create weighted ensemble model
        
        Args:
            weights: 模型权重（基于验证集性能）
            
        Returns:
            weighted_model: 加权模型
        """
        if weights is None:
            # 默认基于之前结果的权重
            weights = {
                'LightGBM': 0.4,    # AUC: 0.6825
                'XGBoost': 0.35,     # AUC: 0.6803
                'RandomForest': 0.25 # AUC: 0.6801
            }
        
        class WeightedEnsemble:
            def __init__(self, models, weights):
                self.models = models
                self.weights = weights
            
            def fit(self, X, y):
                for name, model in self.models.items():
                    model.fit(X, y)
                return self
            
            def predict_proba(self, X):
                predictions = []
                for name, model in self.models.items():
                    pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred * self.weights.get(name, 0))
                
                weighted_pred = np.sum(predictions, axis=0)
                return np.column_stack([1-weighted_pred, weighted_pred])
            
            def predict(self, X):
                proba = self.predict_proba(X)[:, 1]
                return (proba > 0.5).astype(int)
        
        if not self.base_models:
            self.create_base_models()
        
        weighted_model = WeightedEnsemble(self.base_models, weights)
        return weighted_model
    
    def create_bagging_ensemble(self, base_model_name='LightGBM'):
        """
        创建装袋集成模型 / Create bagging ensemble model
        
        Args:
            base_model_name: 基础模型名称
            
        Returns:
            bagging_model: 装袋模型
        """
        if not self.base_models:
            self.create_base_models()
        
        base_model = self.base_models[base_model_name]
        
        bagging_model = BaggingClassifier(
            base_estimator=base_model,
            n_estimators=10,
            max_samples=0.8,
            max_features=0.8,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        return bagging_model
    
    def evaluate_model(self, model, X_train, y_train, X_val, y_val, model_name):
        """
        评估模型性能 / Evaluate model performance
        
        Args:
            model: 模型对象
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
            model_name: 模型名称
            
        Returns:
            metrics: 性能指标字典
        """
        # 训练模型
        model.fit(X_train, y_train)
        
        # 预测
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, average='binary'),
            'recall': recall_score(y_val, y_pred, average='binary'),
            'f1': f1_score(y_val, y_pred, average='binary'),
            'auc': roc_auc_score(y_val, y_pred_proba)
        }
        
        self.performance_results[model_name] = metrics
        
        return metrics
    
    def cross_validate_ensemble(self, model, X, y, model_name, cv=5):
        """
        交叉验证集成模型 / Cross-validate ensemble model
        
        Args:
            model: 模型对象
            X, y: 数据
            model_name: 模型名称
            cv: 交叉验证折数
            
        Returns:
            cv_results: 交叉验证结果
        """
        cv_results = {}
        
        # AUC交叉验证
        auc_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
        cv_results['auc_mean'] = auc_scores.mean()
        cv_results['auc_std'] = auc_scores.std()
        
        # 准确率交叉验证
        acc_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        cv_results['accuracy_mean'] = acc_scores.mean()
        cv_results['accuracy_std'] = acc_scores.std()
        
        # F1分数交叉验证
        f1_scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
        cv_results['f1_mean'] = f1_scores.mean()
        cv_results['f1_std'] = f1_scores.std()
        
        return cv_results
    
    def optimize_ensemble_weights(self, X_train, y_train, X_val, y_val):
        """
        优化集成权重 / Optimize ensemble weights
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
            
        Returns:
            optimal_weights: 最优权重
        """
        if not self.base_models:
            self.create_base_models()
        
        # 训练基础模型
        for name, model in self.base_models.items():
            model.fit(X_train, y_train)
        
        # 获取验证集预测
        predictions = {}
        for name, model in self.base_models.items():
            pred = model.predict_proba(X_val)[:, 1]
            predictions[name] = pred
        
        # 网格搜索最优权重
        best_auc = 0
        best_weights = None
        
        # 生成权重组合
        weight_range = np.linspace(0, 1, 11)
        
        for w1 in weight_range:
            for w2 in weight_range:
                for w3 in weight_range:
                    weights = [w1, w2, w3]
                    weights = np.array(weights) / np.sum(weights)
                    
                    # 计算加权预测
                    weighted_pred = (
                        weights[0] * predictions['LightGBM'] +
                        weights[1] * predictions['XGBoost'] +
                        weights[2] * predictions['RandomForest']
                    )
                    
                    # 计算AUC
                    auc = roc_auc_score(y_val, weighted_pred)
                    
                    if auc > best_auc:
                        best_auc = auc
                        best_weights = {
                            'LightGBM': weights[0],
                            'XGBoost': weights[1],
                            'RandomForest': weights[2]
                        }
        
        return best_weights, best_auc
    
    def comprehensive_evaluation(self, X_train, y_train, X_val, y_val):
        """
        综合评估所有集成方法 / Comprehensive evaluation of all ensemble methods
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
            
        Returns:
            results: 所有方法的评估结果
        """
        results = {}
        
        print("开始综合集成学习评估...")
        
        # 1. 评估基础模型
        print("1. 评估基础模型...")
        base_results = {}
        for name, model in self.base_models.items():
            metrics = self.evaluate_model(model, X_train, y_train, X_val, y_val, name)
            base_results[name] = metrics
            print(f"   {name}: AUC = {metrics['auc']:.4f}")
        
        results['base_models'] = base_results
        
        # 2. 投票集成
        print("2. 评估投票集成...")
        voting_soft = self.create_voting_ensemble('soft')
        voting_metrics = self.evaluate_model(voting_soft, X_train, y_train, X_val, y_val, 'Voting_Soft')
        results['voting_soft'] = voting_metrics
        print(f"   Voting Soft: AUC = {voting_metrics['auc']:.4f}")
        
        voting_hard = self.create_voting_ensemble('hard')
        voting_hard_metrics = self.evaluate_model(voting_hard, X_train, y_train, X_val, y_val, 'Voting_Hard')
        results['voting_hard'] = voting_hard_metrics
        print(f"   Voting Hard: AUC = {voting_hard_metrics['auc']:.4f}")
        
        # 3. 堆叠集成
        print("3. 评估堆叠集成...")
        stacking_lr = self.create_stacking_ensemble(LogisticRegression(random_state=self.random_state))
        stacking_metrics = self.evaluate_model(stacking_lr, X_train, y_train, X_val, y_val, 'Stacking_LR')
        results['stacking_lr'] = stacking_metrics
        print(f"   Stacking LR: AUC = {stacking_metrics['auc']:.4f}")
        
        # 4. 混合集成
        print("4. 评估混合集成...")
        blending = self.create_blending_ensemble()
        blending_metrics = self.evaluate_model(blending, X_train, y_train, X_val, y_val, 'Blending')
        results['blending'] = blending_metrics
        print(f"   Blending: AUC = {blending_metrics['auc']:.4f}")
        
        # 5. 加权集成
        print("5. 评估加权集成...")
        optimal_weights, best_auc = self.optimize_ensemble_weights(X_train, y_train, X_val, y_val)
        weighted = self.create_weighted_ensemble(optimal_weights)
        weighted_metrics = self.evaluate_model(weighted, X_train, y_train, X_val, y_val, 'Weighted_Optimal')
        results['weighted_optimal'] = weighted_metrics
        print(f"   Weighted Optimal: AUC = {weighted_metrics['auc']:.4f}")
        print(f"   Optimal Weights: {optimal_weights}")
        
        # 6. 装袋集成
        print("6. 评估装袋集成...")
        bagging_lgb = self.create_bagging_ensemble('LightGBM')
        bagging_metrics = self.evaluate_model(bagging_lgb, X_train, y_train, X_val, y_val, 'Bagging_LightGBM')
        results['bagging_lgb'] = bagging_metrics
        print(f"   Bagging LightGBM: AUC = {bagging_metrics['auc']:.4f}")
        
        # 找出最佳模型
        best_model_name = max(results.keys(), key=lambda k: results[k]['auc'])
        best_model_auc = results[best_model_name]['auc']
        
        print(f"\n🏆 最佳集成模型: {best_model_name}")
        print(f"📊 最佳AUC: {best_model_auc:.4f}")
        
        return results, best_model_name, best_model_auc
    
    def generate_ensemble_report(self, results, save_path=None):
        """
        生成集成学习报告 / Generate ensemble learning report
        
        Args:
            results: 评估结果
            save_path: 保存路径
            
        Returns:
            report: 报告字典
        """
        report = {
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_comparison': {},
            'best_model': {},
            'performance_summary': {},
            'recommendations': []
        }
        
        # 模型对比
        for model_name, metrics in results.items():
            report['model_comparison'][model_name] = {
                'AUC': f"{metrics['auc']:.4f}",
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1']:.4f}"
            }
        
        # 最佳模型
        best_model = max(results.items(), key=lambda x: x[1]['auc'])
        report['best_model'] = {
            'name': best_model[0],
            'auc': f"{best_model[1]['auc']:.4f}",
            'improvement': f"{(best_model[1]['auc'] - 0.6825):.4f}"  # 与原始最佳模型对比
        }
        
        # 性能总结
        all_aucs = [metrics['auc'] for metrics in results.values()]
        report['performance_summary'] = {
            'mean_auc': f"{np.mean(all_aucs):.4f}",
            'std_auc': f"{np.std(all_aucs):.4f}",
            'min_auc': f"{np.min(all_aucs):.4f}",
            'max_auc': f"{np.max(all_aucs):.4f}"
        }
        
        # 建议
        if best_model[1]['auc'] > 0.6825:
            report['recommendations'].append("✅ 集成学习显著提升了模型性能")
            report['recommendations'].append(f"🎯 推荐使用 {best_model[0]} 作为最终模型")
        else:
            report['recommendations'].append("⚠️ 集成学习提升有限，建议进一步优化特征工程")
        
        if 'weighted_optimal' in results and results['weighted_optimal']['auc'] > 0.6825:
            report['recommendations'].append("🔧 加权集成表现优异，建议优化权重分配策略")
        
        # 保存报告
        if save_path:
            import json
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report

# 使用示例
if __name__ == "__main__":
    # 创建集成优化器
    ensemble_optimizer = EnsembleOptimizer(random_state=42)
    
    # 创建基础模型
    base_models = ensemble_optimizer.create_base_models()
    
    print("集成学习优化模块已准备就绪！")
    print("主要功能:")
    print("1. 多种集成方法：投票、堆叠、混合、加权、装袋")
    print("2. 自动权重优化")
    print("3. 综合性能评估")
    print("4. 交叉验证支持")
    print("5. 详细报告生成")
    print("\n基础模型:")
    for name in base_models.keys():
        print(f"  - {name}")