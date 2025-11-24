"""
模型融合和集成学习模块
实现多种模型融合策略和集成学习方法
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import lightgbm as lgb
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class EnsembleModels:
    """集成模型类"""
    
    def __init__(self):
        self.models = {}
        self.ensemble_model = None
        self.weights = {}
        self.meta_features = {}
        
    def create_base_models(self):
        """创建基础模型"""
        print("=== 创建基础模型 ===")
        
        # LightGBM模型
        self.models['lightgbm'] = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            num_leaves=31,
            random_state=42,
            n_jobs=-1
        )
        
        # XGBoost模型
        self.models['xgboost'] = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
        
        # RandomForest模型
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        # GradientBoosting模型
        self.models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        # LogisticRegression模型
        self.models['logistic_regression'] = LogisticRegression(
            random_state=42,
            max_iter=1000,
            n_jobs=-1
        )
        
        print(f"已创建 {len(self.models)} 个基础模型:")
        for name in self.models.keys():
            print(f"  - {name}")
        
        return self.models
    
    def train_base_models(self, X_train, y_train, cv_folds=5):
        """训练基础模型并评估性能"""
        print("\n=== 训练基础模型 ===")
        
        model_scores = {}
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            print(f"\n训练 {name} 模型...")
            
            # 交叉验证评估
            cv_scores = cross_val_score(model, X_train, y_train, 
                                      cv=cv, scoring='roc_auc', n_jobs=-1)
            
            # 训练完整模型
            model.fit(X_train, y_train)
            
            model_scores[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'cv_scores': cv_scores
            }
            
            print(f"  CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # 根据CV性能确定权重
        self._calculate_weights(model_scores)
        
        return model_scores
    
    def _calculate_weights(self, model_scores):
        """根据模型性能计算权重"""
        print("\n=== 计算模型权重 ===")
        
        # 使用CV AUC分数作为权重基础
        scores = {name: scores['cv_mean'] for name, scores in model_scores.items()}
        
        # 归一化权重
        total_score = sum(scores.values())
        self.weights = {name: score/total_score for name, score in scores.items()}
        
        print("模型权重:")
        for name, weight in sorted(self.weights.items(), key=lambda x: x[1], reverse=True):
            print(f"  {name}: {weight:.4f}")
    
    def weighted_ensemble_predict(self, X):
        """加权集成预测"""
        if not self.weights:
            raise ValueError("请先训练模型以计算权重")
        
        predictions = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X)[:, 1]
            else:
                pred = model.predict(X)
            predictions[name] = pred
        
        # 加权平均
        weighted_pred = np.zeros(len(X))
        for name, pred in predictions.items():
            weighted_pred += self.weights[name] * pred
        
        return weighted_pred
    
    def stacking_ensemble(self, X_train, y_train, X_test, base_models=None, meta_model=None):
        """堆叠集成方法"""
        print("\n=== 堆叠集成 ===")
        
        if base_models is None:
            base_models = list(self.models.keys())
        
        if meta_model is None:
            meta_model = LogisticRegression(random_state=42, max_iter=1000)
        
        # 准备元特征
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        meta_features_train = np.zeros((X_train.shape[0], len(base_models)))
        meta_features_test = np.zeros((X_test.shape[0], len(base_models)))
        
        print("生成元特征...")
        
        for i, model_name in enumerate(base_models):
            print(f"  处理模型: {model_name}")
            model = self.models[model_name]
            
            # 对训练集进行交叉验证预测
            meta_pred = np.zeros(len(X_train))
            for train_idx, val_idx in cv.split(X_train, y_train):
                X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_train_fold, y_train_fold)
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X_val_fold)[:, 1]
                else:
                    pred = model.predict(X_val_fold)
                meta_pred[val_idx] = pred
            
            meta_features_train[:, i] = meta_pred
            
            # 在完整训练集上训练并预测测试集
            model.fit(X_train, y_train)
            if hasattr(model, 'predict_proba'):
                test_pred = model.predict_proba(X_test)[:, 1]
            else:
                test_pred = model.predict(X_test)
            meta_features_test[:, i] = test_pred
        
        # 训练元模型
        print("训练元模型...")
        self.ensemble_model = meta_model
        self.ensemble_model.fit(meta_features_train, y_train)
        
        # 保存元特征
        self.meta_features = {
            'train': meta_features_train,
            'test': meta_features_test,
            'model_names': base_models
        }
        
        return meta_features_train, meta_features_test
    
    def stacking_predict(self, X_meta):
        """使用堆叠模型进行预测"""
        if self.ensemble_model is None:
            raise ValueError("请先进行堆叠集成训练")
        
        if hasattr(self.ensemble_model, 'predict_proba'):
            return self.ensemble_model.predict_proba(X_meta)[:, 1]
        else:
            return self.ensemble_model.predict(X_meta)
    
    def voting_ensemble(self, X_train, y_train, voting='soft'):
        """投票集成方法"""
        print(f"\n=== 投票集成 (voting={voting}) ===")
        
        # 创建投票分类器
        voting_clf = VotingClassifier(
            estimators=[(name, model) for name, model in self.models.items()],
            voting=voting
        )
        
        # 训练投票分类器
        voting_clf.fit(X_train, y_train)
        self.ensemble_model = voting_clf
        
        print("投票集成模型训练完成")
        return voting_clf
    
    def blending_ensemble(self, X_train, y_train, X_test, blend_ratio=0.2):
        """混合集成方法"""
        print(f"\n=== 混合集成 (blend_ratio={blend_ratio}) ===")
        
        # 划分训练集和验证集
        split_idx = int(len(X_train) * (1 - blend_ratio))
        X_train_blend, X_val_blend = X_train[:split_idx], X_train[split_idx:]
        y_train_blend, y_val_blend = y_train[:split_idx], y_train[split_idx:]
        
        # 训练基础模型并生成验证集预测
        val_predictions = np.zeros((len(X_val_blend), len(self.models)))
        test_predictions = np.zeros((len(X_test), len(self.models)))
        
        for i, (name, model) in enumerate(self.models.items()):
            print(f"  训练和预测: {name}")
            
            # 训练模型
            model.fit(X_train_blend, y_train_blend)
            
            # 验证集预测
            if hasattr(model, 'predict_proba'):
                val_pred = model.predict_proba(X_val_blend)[:, 1]
                test_pred = model.predict_proba(X_test)[:, 1]
            else:
                val_pred = model.predict(X_val_blend)
                test_pred = model.predict(X_test)
            
            val_predictions[:, i] = val_pred
            test_predictions[:, i] = test_pred
        
        # 训练元模型
        meta_model = LogisticRegression(random_state=42, max_iter=1000)
        meta_model.fit(val_predictions, y_val_blend)
        
        # 预测测试集
        final_predictions = meta_model.predict_proba(test_predictions)[:, 1]
        
        self.ensemble_model = meta_model
        self.meta_features = {
            'val_predictions': val_predictions,
            'test_predictions': test_predictions
        }
        
        return final_predictions
    
    def evaluate_ensemble(self, X_test, y_test, method_name="ensemble"):
        """评估集成模型"""
        print(f"\n=== 评估集成模型 ({method_name}) ===")
        
        if method_name == "weighted":
            predictions = self.weighted_ensemble_predict(X_test)
        elif method_name == "stacking":
            if 'test' not in self.meta_features:
                raise ValueError("请先进行堆叠集成训练")
            predictions = self.stacking_predict(self.meta_features['test'])
        elif method_name == "blending":
            if 'test_predictions' not in self.meta_features:
                raise ValueError("请先进行混合集成训练")
            predictions = self.ensemble_model.predict_proba(self.meta_features['test_predictions'])[:, 1]
        else:
            raise ValueError(f"未知的集成方法: {method_name}")
        
        # 计算评估指标
        auc_score = roc_auc_score(y_test, predictions)
        
        # 二值化预测用于计算其他指标
        binary_predictions = (predictions > 0.5).astype(int)
        accuracy = accuracy_score(y_test, binary_predictions)
        precision = precision_score(y_test, binary_predictions)
        recall = recall_score(y_test, binary_predictions)
        f1 = f1_score(y_test, binary_predictions)
        
        metrics = {
            'auc': auc_score,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        print(f"集成模型性能 ({method_name}):")
        print(f"  AUC: {auc_score:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        
        return metrics, predictions
    
    def compare_all_methods(self, X_train, y_train, X_test, y_test):
        """比较所有集成方法"""
        print("\n=== 比较所有集成方法 ===")
        
        results = {}
        
        # 1. 加权平均
        print("\n1. 加权平均集成...")
        weighted_metrics, weighted_pred = self.evaluate_ensemble(X_test, y_test, "weighted")
        results['weighted'] = {'metrics': weighted_metrics, 'predictions': weighted_pred}
        
        # 2. 堆叠集成
        print("\n2. 堆叠集成...")
        meta_train, meta_test = self.stacking_ensemble(X_train, y_train, X_test)
        stacking_metrics, stacking_pred = self.evaluate_ensemble(X_test, y_test, "stacking")
        results['stacking'] = {'metrics': stacking_metrics, 'predictions': stacking_pred}
        
        # 3. 混合集成
        print("\n3. 混合集成...")
        blending_pred = self.blending_ensemble(X_train, y_train, X_test)
        blending_metrics = {
            'auc': roc_auc_score(y_test, blending_pred),
            'accuracy': accuracy_score(y_test, (blending_pred > 0.5).astype(int)),
            'precision': precision_score(y_test, (blending_pred > 0.5).astype(int)),
            'recall': recall_score(y_test, (blending_pred > 0.5).astype(int)),
            'f1': f1_score(y_test, (blending_pred > 0.5).astype(int))
        }
        results['blending'] = {'metrics': blending_metrics, 'predictions': blending_pred}
        
        # 4. 投票集成
        print("\n4. 投票集成...")
        self.voting_ensemble(X_train, y_train, voting='soft')
        if hasattr(self.ensemble_model, 'predict_proba'):
            voting_pred = self.ensemble_model.predict_proba(X_test)[:, 1]
        else:
            voting_pred = self.ensemble_model.predict(X_test)
        
        voting_metrics = {
            'auc': roc_auc_score(y_test, voting_pred),
            'accuracy': accuracy_score(y_test, (voting_pred > 0.5).astype(int)),
            'precision': precision_score(y_test, (voting_pred > 0.5).astype(int)),
            'recall': recall_score(y_test, (voting_pred > 0.5).astype(int)),
            'f1': f1_score(y_test, (voting_pred > 0.5).astype(int))
        }
        results['voting'] = {'metrics': voting_metrics, 'predictions': voting_pred}
        
        # 比较结果
        print("\n=== 集成方法比较 ===")
        comparison_df = pd.DataFrame({
            method: metrics['metrics'] 
            for method, metrics in results.items()
        }).T
        
        print(comparison_df.round(4))
        
        # 找出最佳方法
        best_method = comparison_df['auc'].idxmax()
        best_auc = comparison_df.loc[best_method, 'auc']
        
        print(f"\n🏆 最佳集成方法: {best_method} (AUC = {best_auc:.4f})")
        
        return results, comparison_df
    
    def save_ensemble_model(self, filepath='ensemble_model.pkl'):
        """保存集成模型"""
        import pickle
        
        ensemble_data = {
            'models': self.models,
            'ensemble_model': self.ensemble_model,
            'weights': self.weights,
            'meta_features': self.meta_features
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(ensemble_data, f)
        
        print(f"集成模型已保存到: {filepath}")
    
    def load_ensemble_model(self, filepath='ensemble_model.pkl'):
        """加载集成模型"""
        import pickle
        
        with open(filepath, 'rb') as f:
            ensemble_data = pickle.load(f)
        
        self.models = ensemble_data['models']
        self.ensemble_model = ensemble_data['ensemble_model']
        self.weights = ensemble_data['weights']
        self.meta_features = ensemble_data['meta_features']
        
        print(f"集成模型已从 {filepath} 加载")

if __name__ == "__main__":
    # 测试集成模型
    from data_preprocessing import create_sample_data
    
    # 创建示例数据
    sample_data = create_sample_data(n_samples=5000)
    
    # 准备数据
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    
    # 编码类别特征
    le_dict = {}
    for col in ['msno', 'song_id', 'source_system_tab', 'source_screen_name', 'source_type']:
        if col in sample_data.columns:
            le = LabelEncoder()
            sample_data[col] = le.fit_transform(sample_data[col])
            le_dict[col] = le
    
    # 准备训练和测试数据
    feature_cols = [col for col in sample_data.columns if col != 'target']
    X = sample_data[feature_cols]
    y = sample_data['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 初始化集成模型
    ensemble = EnsembleModels()
    
    # 创建和训练基础模型
    ensemble.create_base_models()
    model_scores = ensemble.train_base_models(X_train, y_train)
    
    # 比较所有集成方法
    results, comparison = ensemble.compare_all_methods(X_train, y_train, X_test, y_test)
    
    print("\n集成模型测试完成！")