"""
深度学习推荐系统模型实现 / Deep Learning Recommendation System Models
实现DCN V2、DIN、Wide & Deep等先进推荐算法
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class RecommendationDataset(Dataset):
    """
    推荐系统数据集类 / Recommendation Dataset Class
    """
    def __init__(self, features, labels, categorical_cols=None, continuous_cols=None):
        self.features = features
        self.labels = labels
        self.categorical_cols = categorical_cols or []
        self.continuous_cols = continuous_cols or []
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        feature_dict = {}
        
        # 分类特征
        for col in self.categorical_cols:
            feature_dict[col] = torch.tensor(self.features[col].iloc[idx], dtype=torch.long)
        
        # 连续特征
        for col in self.continuous_cols:
            feature_dict[col] = torch.tensor(self.features[col].iloc[idx], dtype=torch.float32)
        
        label = torch.tensor(self.labels.iloc[idx], dtype=torch.float32)
        
        return feature_dict, label

class DCNv2(nn.Module):
    """
    DCN V2模型实现 / DCN V2 Model Implementation
    Deep & Cross Network V2 for recommendation
    """
    def __init__(self, feature_dims, embedding_dim=8, hidden_dims=[128, 64], cross_layers=3, dropout=0.2):
        super(DCNv2, self).__init__()
        
        self.feature_dims = feature_dims
        self.embedding_dim = embedding_dim
        self.cross_layers = cross_layers
        
        # 嵌入层
        self.embeddings = nn.ModuleDict()
        for feature, dim in feature_dims.items():
            if dim > 1:  # 分类特征
                self.embeddings[feature] = nn.Embedding(dim, embedding_dim)
        
        # 计算总嵌入维度
        total_embedding_dim = sum([embedding_dim for dim in feature_dims.values() if dim > 1])
        
        # Deep Network
        deep_layers = []
        input_dim = total_embedding_dim
        
        for hidden_dim in hidden_dims:
            deep_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.deep_network = nn.Sequential(*deep_layers)
        
        # Cross Network
        self.cross_network = nn.ModuleList()
        for _ in range(cross_layers):
            self.cross_network.append(nn.Linear(total_embedding_dim, total_embedding_dim))
        
        # 输出层
        self.output_layer = nn.Linear(input_dim + total_embedding_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 嵌入处理
        embeddings = []
        for feature, value in x.items():
            if feature in self.embeddings:
                emb = self.embeddings[feature](value)
                embeddings.append(emb)
        
        if embeddings:
            x_emb = torch.cat(embeddings, dim=1)
        else:
            x_emb = torch.zeros(x[list(x.keys())[0]].shape[0], 1).to(x[list(x.keys())[0]].device)
        
        # Cross Network
        x_cross = x_emb
        for cross_layer in self.cross_network:
            x_cross = x_emb * cross_layer(x_cross) + x_cross
        
        # Deep Network
        x_deep = self.deep_network(x_emb)
        
        # 组合
        x_combined = torch.cat([x_cross, x_deep], dim=1)
        
        # 输出
        output = self.output_layer(x_combined)
        return self.sigmoid(output).squeeze()

class DIN(nn.Module):
    """
    DIN模型实现 / DIN Model Implementation
    Deep Interest Network for recommendation
    """
    def __init__(self, feature_dims, embedding_dim=8, hidden_dims=[128, 64], attention_units=64, dropout=0.2):
        super(DIN, self).__init__()
        
        self.feature_dims = feature_dims
        self.embedding_dim = embedding_dim
        
        # 嵌入层
        self.embeddings = nn.ModuleDict()
        for feature, dim in feature_dims.items():
            if dim > 1:
                self.embeddings[feature] = nn.Embedding(dim, embedding_dim)
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim * 3, attention_units),
            nn.ReLU(),
            nn.Linear(attention_units, 1),
            nn.Softmax(dim=1)
        )
        
        # MLP
        mlp_layers = []
        input_dim = embedding_dim * 3  # user + item + behavior
        
        for hidden_dim in hidden_dims:
            mlp_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 输出层
        self.output_layer = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 嵌入处理
        user_emb = self.embeddings.get('user_id', nn.Embedding(1, self.embedding_dim).to(x['user_id'].device))(x['user_id'])
        item_emb = self.embeddings.get('song_id', nn.Embedding(1, self.embedding_dim).to(x['song_id'].device))(x['song_id'])
        
        # 假设有历史行为特征
        if 'history_behavior' in x:
            behavior_emb = self.embeddings.get('history_behavior', nn.Embedding(1, self.embedding_dim).to(x['history_behavior'].device))(x['history_behavior'])
        else:
            behavior_emb = torch.zeros_like(user_emb)
        
        # 注意力机制
        concat_emb = torch.cat([user_emb.unsqueeze(1), item_emb.unsqueeze(1), behavior_emb.unsqueeze(1)], dim=1)
        attention_weights = self.attention(concat_emb)
        
        # 加权求和
        weighted_emb = torch.sum(concat_emb * attention_weights, dim=1)
        
        # MLP
        mlp_output = self.mlp(weighted_emb)
        
        # 输出
        output = self.output_layer(mlp_output)
        return self.sigmoid(output).squeeze()

class WideAndDeep(nn.Module):
    """
    Wide & Deep模型实现 / Wide & Deep Model Implementation
    """
    def __init__(self, feature_dims, embedding_dim=8, hidden_dims=[128, 64], dropout=0.2):
        super(WideAndDeep, self).__init__()
        
        self.feature_dims = feature_dims
        self.embedding_dim = embedding_dim
        
        # Wide部分（线性模型）
        self.wide_linear = nn.Linear(sum(feature_dims.values()), 1)
        
        # Deep部分（嵌入+MLP）
        self.embeddings = nn.ModuleDict()
        for feature, dim in feature_dims.items():
            if dim > 1:
                self.embeddings[feature] = nn.Embedding(dim, embedding_dim)
        
        total_embedding_dim = sum([embedding_dim for dim in feature_dims.values() if dim > 1])
        
        deep_layers = []
        input_dim = total_embedding_dim
        
        for hidden_dim in hidden_dims:
            deep_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.deep_network = nn.Sequential(*deep_layers)
        
        # 输出层
        self.output_layer = nn.Linear(input_dim + 1, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Wide部分
        wide_features = []
        for feature, value in x.items():
            if feature in self.feature_dims:
                # 将分类特征转换为one-hot
                one_hot = torch.zeros(value.shape[0], self.feature_dims[feature]).to(value.device)
                one_hot.scatter_(1, value.unsqueeze(1), 1)
                wide_features.append(one_hot)
        
        if wide_features:
            wide_input = torch.cat(wide_features, dim=1)
            wide_output = self.wide_linear(wide_input)
        else:
            wide_output = torch.zeros(x[list(x.keys())[0]].shape[0], 1).to(x[list(x.keys())[0]].device)
        
        # Deep部分
        embeddings = []
        for feature, value in x.items():
            if feature in self.embeddings:
                emb = self.embeddings[feature](value)
                embeddings.append(emb)
        
        if embeddings:
            deep_input = torch.cat(embeddings, dim=1)
            deep_output = self.deep_network(deep_input)
        else:
            deep_output = torch.zeros(x[list(x.keys())[0]].shape[0], 1).to(x[list(x.keys())[0]].device)
        
        # 组合
        combined = torch.cat([wide_output, deep_output], dim=1)
        output = self.output_layer(combined)
        
        return self.sigmoid(output).squeeze()

class DeepLearningRecommender:
    """
    深度学习推荐系统训练器 / Deep Learning Recommendation System Trainer
    """
    def __init__(self, model_type='DCNv2', device=None):
        self.model_type = model_type
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.label_encoders = {}
        self.scalers = {}
        self.feature_dims = {}
        self.categorical_cols = []
        self.continuous_cols = []
        
    def prepare_data(self, df, target_col='target', categorical_cols=None, continuous_cols=None):
        """
        准备数据 / Prepare data
        
        Args:
            df: 数据框
            target_col: 目标列名
            categorical_cols: 分类特征列名
            continuous_cols: 连续特征列名
            
        Returns:
            processed_df: 处理后的数据框
        """
        df_processed = df.copy()
        
        # 自动识别特征类型
        if categorical_cols is None:
            categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()
            if target_col in categorical_cols:
                categorical_cols.remove(target_col)
        
        if continuous_cols is None:
            continuous_cols = df_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
            # 修复：使用列表检查而不是直接比较
            if target_col in continuous_cols:
                continuous_cols.remove(target_col)
        
        self.categorical_cols = categorical_cols
        self.continuous_cols = continuous_cols
        
        # 编码分类特征
        for col in categorical_cols:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                self.label_encoders[col] = le
                self.feature_dims[col] = len(le.classes_)
        
        # 标准化连续特征
        for col in continuous_cols:
            if col in df_processed.columns:
                scaler = StandardScaler()
                df_processed[col] = scaler.fit_transform(df_processed[[col]])
                self.scalers[col] = scaler
                self.feature_dims[col] = 1  # 连续特征维度为1
        
        return df_processed
    
    def create_model(self, **kwargs):
        """
        创建模型 / Create model
        
        Args:
            **kwargs: 模型参数
            
        Returns:
            model: 深度学习模型
        """
        if self.model_type == 'DCNv2':
            self.model = DCNv2(
                feature_dims=self.feature_dims,
                embedding_dim=kwargs.get('embedding_dim', 8),
                hidden_dims=kwargs.get('hidden_dims', [128, 64]),
                cross_layers=kwargs.get('cross_layers', 3),
                dropout=kwargs.get('dropout', 0.2)
            )
        elif self.model_type == 'DIN':
            self.model = DIN(
                feature_dims=self.feature_dims,
                embedding_dim=kwargs.get('embedding_dim', 8),
                hidden_dims=kwargs.get('hidden_dims', [128, 64]),
                attention_units=kwargs.get('attention_units', 64),
                dropout=kwargs.get('dropout', 0.2)
            )
        elif self.model_type == 'WideAndDeep':
            self.model = WideAndDeep(
                feature_dims=self.feature_dims,
                embedding_dim=kwargs.get('embedding_dim', 8),
                hidden_dims=kwargs.get('hidden_dims', [128, 64]),
                dropout=kwargs.get('dropout', 0.2)
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        self.model.to(self.device)
        return self.model
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=1024, learning_rate=0.001):
        """
        训练模型 / Train model
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            
        Returns:
            history: 训练历史
        """
        if self.model is None:
            self.create_model()
        
        # 创建数据集和数据加载器
        train_dataset = RecommendationDataset(X_train, y_train, self.categorical_cols, self.continuous_cols)
        val_dataset = RecommendationDataset(X_val, y_val, self.categorical_cols, self.continuous_cols)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 优化器和损失函数
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.BCELoss()
        
        # 训练历史
        history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
        
        best_auc = 0
        best_model_state = None
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0
            
            for batch_features, batch_labels in train_loader:
                # 移动数据到设备
                batch_features = {k: v.to(self.device) for k, v in batch_features.items()}
                batch_labels = batch_labels.to(self.device)
                
                # 前向传播
                optimizer.zero_grad()
                outputs = self.model(batch_features)
                loss = criterion(outputs, batch_labels)
                
                # 反向传播
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证阶段
            self.model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch_features, batch_labels in val_loader:
                    batch_features = {k: v.to(self.device) for k, v in batch_features.items()}
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = self.model(batch_features)
                    loss = criterion(outputs, batch_labels)
                    
                    val_loss += loss.item()
                    all_preds.extend(outputs.cpu().numpy())
                    all_labels.extend(batch_labels.cpu().numpy())
            
            # 计算指标
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            val_auc = roc_auc_score(all_labels, all_preds)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_auc'].append(val_auc)
            
            # 保存最佳模型
            if val_auc > best_auc:
                best_auc = val_auc
                best_model_state = self.model.state_dict().copy()
            
            # 打印进度
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}')
        
        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return history
    
    def predict(self, X, batch_size=1024):
        """
        预测 / Predict
        
        Args:
            X: 特征数据
            batch_size: 批次大小
            
        Returns:
            predictions: 预测结果
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        self.model.eval()
        
        # 创建数据集
        dummy_labels = pd.Series([0] * len(X))  # 假标签
        dataset = RecommendationDataset(X, dummy_labels, self.categorical_cols, self.continuous_cols)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        all_preds = []
        
        with torch.no_grad():
            for batch_features, _ in loader:
                batch_features = {k: v.to(self.device) for k, v in batch_features.items()}
                outputs = self.model(batch_features)
                all_preds.extend(outputs.cpu().numpy())
        
        return np.array(all_preds)
    
    def evaluate(self, X, y):
        """
        评估模型 / Evaluate model
        
        Args:
            X: 特征数据
            y: 真实标签
            
        Returns:
            metrics: 性能指标
        """
        y_pred_proba = self.predict(X)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='binary'),
            'recall': recall_score(y, y_pred, average='binary'),
            'f1': f1_score(y, y_pred, average='binary'),
            'auc': roc_auc_score(y, y_pred_proba)
        }
        
        return metrics

# 使用示例
if __name__ == "__main__":
    # 创建深度学习推荐器
    recommender = DeepLearningRecommender(model_type='DCNv2')
    
    print("深度学习推荐系统模型已准备就绪！")
    print("支持的模型:")
    print("1. DCNv2 - Deep & Cross Network V2")
    print("2. DIN - Deep Interest Network")
    print("3. Wide & Deep - Wide and Deep Learning")
    print("\n主要功能:")
    print("- 自动特征编码和标准化")
    print("- 灵活的模型配置")
    print("- 完整的训练和评估流程")
    print("- GPU加速支持")