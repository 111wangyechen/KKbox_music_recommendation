import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
import joblib
import os

# 设置随机种子
np.random.seed(42)

class RecommendationModels:
    def __init__(self, data):
        self.data = data
        self.models = {}
        self.best_params = {}
        
    def prepare_data(self, test_size=0.2):
        """准备训练和测试数据"""
        # 特征选择
        feature_columns = ['msno', 'song_id', 'source_system_tab', 'source_screen_name', 'source_type']
        if 'user_song_interaction' in self.data.columns:
            feature_columns.append('user_song_interaction')
        
        # 确保所有特征都存在
        X = self.data[[col for col in feature_columns if col in self.data.columns]]
        y = self.data['target']
        
        # 分割训练和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
        
        print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def train_lightgbm(self, X_train, y_train, params=None):
        """训练LightGBM模型"""
        print("\n=== 训练LightGBM模型 ===")
        
        if params is None:
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'learning_rate': 0.1,
                'num_leaves': 31,
                'max_depth': -1,
                'min_data_in_leaf': 20,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1,
                'random_state': 42
            }
        
        # 创建LightGBM数据集
        lgb_train = lgb.Dataset(X_train, y_train)
        
        # 训练模型
        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=100
        )
        
        self.models['lightgbm'] = model
        self.best_params['lightgbm'] = params
        
        print("LightGBM模型训练完成")
        return model
    
    def train_matrix_factorization(self, X_train, y_train, factors=64):
        """使用协同过滤的矩阵分解算法（基于implicit库的ALS）"""
        print("\n=== 训练矩阵分解模型（ALS） ===")
        
        # 创建用户-物品交互矩阵
        # 这里使用正样本（target=1）作为交互
        positive_interactions = X_train.copy()
        positive_interactions['target'] = y_train
        positive_interactions = positive_interactions[positive_interactions['target'] == 1]
        
        # 创建稀疏矩阵
        user_ids = positive_interactions['msno'].values
        item_ids = positive_interactions['song_id'].values
        data = np.ones(len(user_ids))
        
        # 确保用户ID和物品ID是连续的整数
        unique_users = np.unique(user_ids)
        unique_items = np.unique(item_ids)
        user_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        item_map = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        mapped_user_ids = [user_map[uid] for uid in user_ids]
        mapped_item_ids = [item_map[item_id] for item_id in item_ids]
        
        # 创建用户-物品稀疏矩阵 (items × users 格式，implicit库要求)
        sparse_matrix = csr_matrix((data, (mapped_item_ids, mapped_user_ids)))
        
        # 训练ALS模型
        model = AlternatingLeastSquares(
            factors=factors,
            regularization=0.01,
            iterations=50,
            calculate_training_loss=True,
            random_state=42
        )
        
        model.fit(sparse_matrix)
        
        self.models['matrix_factorization'] = {
            'model': model,
            'user_map': user_map,
            'item_map': item_map,
            'unique_users': unique_users,
            'unique_items': unique_items
        }
        
        print("矩阵分解模型训练完成")
        return self.models['matrix_factorization']
    
    def train_bpr(self, X_train, y_train, factors=64):
        """训练贝叶斯个性化排序（BPR）模型"""
        print("\n=== 训练BPR模型 ===")
        
        # 与ALS类似，创建用户-物品交互矩阵
        positive_interactions = X_train.copy()
        positive_interactions['target'] = y_train
        positive_interactions = positive_interactions[positive_interactions['target'] == 1]
        
        # 创建稀疏矩阵
        user_ids = positive_interactions['msno'].values
        item_ids = positive_interactions['song_id'].values
        data = np.ones(len(user_ids))
        
        # 确保用户ID和物品ID是连续的整数
        unique_users = np.unique(user_ids)
        unique_items = np.unique(item_ids)
        user_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        item_map = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        mapped_user_ids = [user_map[uid] for uid in user_ids]
        mapped_item_ids = [item_map[item_id] for item_id in item_ids]
        
        # 创建用户-物品稀疏矩阵
        sparse_matrix = csr_matrix((data, (mapped_item_ids, mapped_user_ids)))
        
        # 训练BPR模型
        model = BayesianPersonalizedRanking(
            factors=factors,
            regularization=0.01,
            iterations=50,
            learning_rate=0.01,
            random_state=42
        )
        
        model.fit(sparse_matrix)
        
        self.models['bpr'] = {
            'model': model,
            'user_map': user_map,
            'item_map': item_map,
            'unique_users': unique_users,
            'unique_items': unique_items
        }
        
        print("BPR模型训练完成")
        return self.models['bpr']
    
    def predict_lightgbm(self, model, X_test):
        """LightGBM模型预测"""
        return model.predict(X_test)
    
    def predict_matrix_factorization(self, model_dict, X_test):
        """矩阵分解模型预测"""
        model = model_dict['model']
        user_map = model_dict['user_map']
        item_map = model_dict['item_map']
        
        predictions = []
        for _, row in X_test.iterrows():
            user_id = row['msno']
            item_id = row['song_id']
            
            try:
                # 检查用户和物品是否在训练集中
                if user_id in user_map and item_id in item_map:
                    mapped_user = user_map[user_id]
                    mapped_item = item_map[item_id]
                    
                    # 检查映射索引是否在有效范围内
                    if mapped_user < len(model.user_factors) and mapped_item < len(model.item_factors):
                        # 获取用户和物品的嵌入向量
                        user_embedding = model.user_factors[mapped_user]
                        item_embedding = model.item_factors[mapped_item]
                        # 计算相似度得分
                        score = np.dot(user_embedding, item_embedding)
                        # 转换为概率范围
                        prob = 1 / (1 + np.exp(-score))
                    else:
                        prob = 0.5  # 索引超出范围，使用默认概率
                else:
                    prob = 0.5  # 对于未知用户或物品，使用默认概率
            except Exception as e:
                # 捕获任何异常，使用默认概率
                print(f"预测时出错: {e}")
                prob = 0.5
            
            predictions.append(prob)
        
        return np.array(predictions)
    
    def predict_bpr(self, model_dict, X_test):
        """BPR模型预测"""
        # BPR的预测方式与矩阵分解类似
        return self.predict_matrix_factorization(model_dict, X_test)
    
    def evaluate_model(self, model_name, X_test, y_test):
        """评估模型性能"""
        print(f"\n=== 评估{model_name}模型 ===")
        
        if model_name == 'lightgbm':
            predictions = self.predict_lightgbm(self.models['lightgbm'], X_test)
        elif model_name == 'matrix_factorization':
            predictions = self.predict_matrix_factorization(self.models['matrix_factorization'], X_test)
        elif model_name == 'bpr':
            predictions = self.predict_bpr(self.models['bpr'], X_test)
        else:
            raise ValueError(f"未知模型: {model_name}")
        
        # 计算ROC AUC分数
        auc_score = roc_auc_score(y_test, predictions)
        print(f"{model_name} ROC AUC 分数: {auc_score:.4f}")
        
        return auc_score
    
    def hyperparameter_tuning(self, X_train, y_train, X_val, y_val):
        """超参数调优（简单示例）"""
        print("\n=== 超参数调优 ===")
        
        # LightGBM超参数调优
        best_auc = 0
        best_params = None
        
        param_grid = {
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [31, 63, 127],
            'max_depth': [-1, 10, 20]
        }
        
        for lr in param_grid['learning_rate']:
            for num_leaves in param_grid['num_leaves']:
                for max_depth in param_grid['max_depth']:
                    params = {
                        'objective': 'binary',
                        'metric': 'auc',
                        'boosting_type': 'gbdt',
                        'learning_rate': lr,
                        'num_leaves': num_leaves,
                        'max_depth': max_depth,
                        'min_data_in_leaf': 20,
                        'subsample': 0.8,
                        'colsample_bytree': 0.8,
                        'random_state': 42
                    }
                    
                    lgb_train = lgb.Dataset(X_train, y_train)
                    model = lgb.train(params, lgb_train, num_boost_round=50)
                    
                    predictions = model.predict(X_val)
                    auc_score = roc_auc_score(y_val, predictions)
                    
                    print(f"学习率={lr}, 叶子数={num_leaves}, 最大深度={max_depth}: AUC={auc_score:.4f}")
                    
                    if auc_score > best_auc:
                        best_auc = auc_score
                        best_params = params.copy()
        
        print(f"\n最佳LightGBM参数: {best_params}")
        print(f"最佳AUC分数: {best_auc:.4f}")
        
        self.best_params['lightgbm'] = best_params
        return best_params
    
    def save_models(self, directory='models'):
        """保存模型"""
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        # 保存LightGBM模型
        if 'lightgbm' in self.models:
            self.models['lightgbm'].save_model(f'{directory}/lightgbm_model.txt')
            joblib.dump(self.best_params['lightgbm'], f'{directory}/lightgbm_params.pkl')
        
        # 保存矩阵分解和BPR模型
        for model_type in ['matrix_factorization', 'bpr']:
            if model_type in self.models:
                joblib.dump(self.models[model_type], f'{directory}/{model_type}_model.pkl')
        
        print(f"所有模型已保存到 {directory} 目录")

if __name__ == "__main__":
    # 加载预处理后的数据
    if os.path.exists('../datasets/processed_train_data.csv'):
        data = pd.read_csv('../datasets/processed_train_data.csv')
    else:
        # 如果没有预处理数据，创建示例数据
        from data_preprocessing import create_sample_data, preprocess_data
        sample_data = create_sample_data()
        data, _ = preprocess_data(sample_data)
    
    # 初始化推荐模型
    rec_models = RecommendationModels(data)
    
    # 准备数据
    X_train, X_test, y_train, y_test = rec_models.prepare_data()
    
    # 划分验证集用于超参数调优
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # 超参数调优
    best_params = rec_models.hyperparameter_tuning(X_train_sub, y_train_sub, X_val, y_val)
    
    # 使用最佳参数训练所有模型
    rec_models.train_lightgbm(X_train, y_train, best_params)
    rec_models.train_matrix_factorization(X_train, y_train)
    rec_models.train_bpr(X_train, y_train)
    
    # 评估所有模型
    lightgbm_auc = rec_models.evaluate_model('lightgbm', X_test, y_test)
    mf_auc = rec_models.evaluate_model('matrix_factorization', X_test, y_test)
    bpr_auc = rec_models.evaluate_model('bpr', X_test, y_test)
    
    # 比较模型性能
    print("\n=== 模型性能比较 ===")
    print(f"LightGBM AUC: {lightgbm_auc:.4f}")
    print(f"矩阵分解 AUC: {mf_auc:.4f}")
    print(f"BPR AUC: {bpr_auc:.4f}")
    
    # 找出最佳模型
    auc_scores = {
        'LightGBM': lightgbm_auc,
        '矩阵分解': mf_auc,
        'BPR': bpr_auc
    }
    best_model = max(auc_scores, key=auc_scores.get)
    print(f"\n最佳模型: {best_model} (AUC: {auc_scores[best_model]:.4f})")
    
    # 保存模型
    rec_models.save_models()