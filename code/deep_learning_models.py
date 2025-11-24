"""
深度学习推荐模型模块
包含DCN V2、DIN、Transformer等先进推荐算法实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class RecommendationDataset(Dataset):
    """推荐系统数据集类"""
    
    def __init__(self, df, feature_cols, target_col='target'):
        self.df = df.copy()
        self.feature_cols = feature_cols
        self.target_col = target_col
        
        # 处理缺失值
        for col in feature_cols:
            if self.df[col].dtype == 'object':
                self.df[col].fillna('unknown', inplace=True)
            else:
                self.df[col].fillna(0, inplace=True)
        
        # 编码类别特征
        self.encoders = {}
        for col in feature_cols:
            if self.df[col].dtype == 'object':
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.encoders[col] = le
        
        self.features = self.df[feature_cols].values
        self.targets = self.df[target_col].values if target_col in self.df.columns else None
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        features = torch.FloatTensor(self.features[idx])
        if self.targets is not None:
            target = torch.FloatTensor([self.targets[idx]])
            return features, target
        return features

class CrossNetwork(nn.Module):
    """Cross Network - DCN的核心组件"""
    
    def __init__(self, input_dim, num_layers):
        super(CrossNetwork, self).__init__()
        self.num_layers = num_layers
        self.cross_weights = nn.ParameterList([
            nn.Parameter(torch.randn(input_dim)) for _ in range(num_layers)
        ])
        self.cross_bias = nn.ParameterList([
            nn.Parameter(torch.randn(input_dim)) for _ in range(num_layers)
        ])
        
    def forward(self, x):
        x0 = x
        for i in range(self.num_layers):
            xw = torch.matmul(x, self.cross_weights[i])
            x = x0 * xw + self.cross_bias[i] + x
        return x

class DCNV2(nn.Module):
    """Deep & Cross Network V2"""
    
    def __init__(self, input_dim, hidden_dims=[256, 128, 64], cross_layers=3, dropout_rate=0.2):
        super(DCNV2, self).__init__()
        
        # Cross Network
        self.cross_network = CrossNetwork(input_dim, cross_layers)
        
        # Deep Network
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        self.deep_network = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Linear(input_dim + hidden_dims[-1], 1)
        
    def forward(self, x):
        # Cross Network输出
        cross_out = self.cross_network(x)
        
        # Deep Network输出
        deep_out = self.deep_network(x)
        
        # 拼接并输出
        combined = torch.cat([cross_out, deep_out], dim=1)
        output = torch.sigmoid(self.output_layer(combined))
        
        return output.squeeze()

class AttentionLayer(nn.Module):
    """注意力机制层"""
    
    def __init__(self, hidden_dim, attention_dim=64):
        super(AttentionLayer, self).__init__()
        self.attention_dim = attention_dim
        self.W = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.v = nn.Linear(attention_dim, 1, bias=False)
        
    def forward(self, hidden_states):
        # hidden_states: [batch_size, seq_len, hidden_dim]
        attention_scores = self.v(torch.tanh(self.W(hidden_states)))  # [batch_size, seq_len, 1]
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, seq_len, 1]
        
        # 加权求和
        weighted_output = torch.sum(hidden_states * attention_weights, dim=1)  # [batch_size, hidden_dim]
        
        return weighted_output, attention_weights

class DIN(nn.Module):
    """Deep Interest Network"""
    
    def __init__(self, input_dim, embedding_dim=64, hidden_dims=[256, 128, 64], 
                 attention_dim=64, dropout_rate=0.2):
        super(DIN, self).__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # Embedding层
        self.user_embedding = nn.Embedding(10000, embedding_dim)  # 假设最多10000个用户
        self.item_embedding = nn.Embedding(10000, embedding_dim)  # 假设最多10000个物品
        
        # 注意力层
        self.attention_layer = AttentionLayer(embedding_dim * 2, attention_dim)
        
        # MLP层
        mlp_input_dim = embedding_dim * 2 + input_dim
        layers = []
        prev_dim = mlp_input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
    def forward(self, x, user_ids, item_ids, candidate_items=None):
        # 获取用户和物品嵌入
        user_emb = self.user_embedding(user_ids)  # [batch_size, embedding_dim]
        item_emb = self.item_embedding(item_ids)  # [batch_size, embedding_dim]
        
        # 拼接用户和物品嵌入
        user_item_emb = torch.cat([user_emb, item_emb], dim=1)  # [batch_size, embedding_dim*2]
        
        # 如果有候选物品列表，应用注意力机制
        if candidate_items is not None:
            candidate_emb = self.item_embedding(candidate_items)  # [batch_size, num_candidates, embedding_dim]
            # 扩展用户嵌入以匹配候选物品
            user_expanded = user_emb.unsqueeze(1).expand(-1, candidate_emb.size(1), -1)
            candidate_user_emb = torch.cat([user_expanded, candidate_emb], dim=2)
            
            # 应用注意力
            attended_emb, attention_weights = self.attention_layer(candidate_user_emb)
            user_item_emb = attended_emb
        
        # 拼接原始特征和嵌入特征
        combined = torch.cat([x, user_item_emb], dim=1)
        
        # 通过MLP
        mlp_out = self.mlp(combined)
        
        # 输出
        output = torch.sigmoid(self.output_layer(mlp_out))
        
        return output.squeeze()

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Final linear layer
        output = self.w_o(context)
        
        return output, attention_weights

class TransformerRecommendation(nn.Module):
    """基于Transformer的推荐模型"""
    
    def __init__(self, input_dim, d_model=256, num_heads=8, num_layers=3, 
                 d_ff=512, dropout=0.1, max_seq_len=100):
        super(TransformerRecommendation, self).__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(max_seq_len, d_model))
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        
        # Output layers
        self.output_projection = nn.Linear(d_model, 1)
        
    def forward(self, x, mask=None):
        # Project input to model dimension
        x = self.input_projection(x)  # [batch_size, seq_len, d_model]
        
        # Add positional encoding
        seq_len = x.size(1)
        if seq_len <= self.positional_encoding.size(0):
            x = x + self.positional_encoding[:seq_len].unsqueeze(0)
        
        # Apply transformer layers
        for layer in self.transformer_layers:
            x = layer(x, src_key_padding_mask=mask) if mask is not None else layer(x)
        
        # Global average pooling
        pooled = torch.mean(x, dim=1)  # [batch_size, d_model]
        
        # Output
        output = torch.sigmoid(self.output_projection(pooled))
        
        return output.squeeze()

class DeepLearningModels:
    """深度学习模型管理类"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.models = {}
        self.optimizers = {}
        self.criterion = nn.BCELoss()
        
    def create_dcn_v2_model(self, input_dim, **kwargs):
        """创建DCN V2模型"""
        model = DCNV2(input_dim, **kwargs).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        self.models['dcn_v2'] = model
        self.optimizers['dcn_v2'] = optimizer
        
        return model, optimizer
    
    def create_din_model(self, input_dim, **kwargs):
        """创建DIN模型"""
        model = DIN(input_dim, **kwargs).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        self.models['din'] = model
        self.optimizers['din'] = optimizer
        
        return model, optimizer
    
    def create_transformer_model(self, input_dim, **kwargs):
        """创建Transformer模型"""
        model = TransformerRecommendation(input_dim, **kwargs).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        self.models['transformer'] = model
        self.optimizers['transformer'] = optimizer
        
        return model, optimizer
    
    def train_model(self, model_name, train_loader, val_loader=None, epochs=10, patience=3):
        """训练模型"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        
        model = self.models[model_name]
        optimizer = self.optimizers[model_name]
        
        best_val_auc = 0
        patience_counter = 0
        
        train_losses = []
        val_aucs = []
        
        print(f"开始训练 {model_name} 模型...")
        
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0
            
            for batch_idx, (features, targets) in enumerate(train_loader):
                features, targets = features.to(self.device), targets.to(self.device).squeeze()
                
                optimizer.zero_grad()
                
                # 前向传播
                if model_name == 'din':
                    # DIN需要额外的用户ID和物品ID
                    # 这里简化处理，使用特征的前两列作为用户ID和物品ID
                    user_ids = features[:, 0].long()
                    item_ids = features[:, 1].long()
                    outputs = model(features, user_ids, item_ids)
                else:
                    outputs = model(features)
                
                loss = self.criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # 验证阶段
            if val_loader is not None:
                val_auc = self.evaluate_model(model_name, val_loader)
                val_aucs.append(val_auc)
                
                print(f"Epoch {epoch+1}/{epochs}: Train Loss = {avg_train_loss:.4f}, Val AUC = {val_auc:.4f}")
                
                # 早停机制
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    patience_counter = 0
                    # 保存最佳模型
                    torch.save(model.state_dict(), f'best_{model_name}_model.pth')
                else:
                    patience_counter += 1
                    
                if patience_counter >= patience:
                    print(f"早停触发，在第 {epoch+1} 轮停止训练")
                    break
            else:
                print(f"Epoch {epoch+1}/{epochs}: Train Loss = {avg_train_loss:.4f}")
        
        return train_losses, val_aucs
    
    def evaluate_model(self, model_name, data_loader):
        """评估模型"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        
        model = self.models[model_name]
        model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for features, targets in data_loader:
                features, targets = features.to(self.device), targets.to(self.device).squeeze()
                
                if model_name == 'din':
                    user_ids = features[:, 0].long()
                    item_ids = features[:, 1].long()
                    outputs = model(features, user_ids, item_ids)
                else:
                    outputs = model(features)
                
                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        auc_score = roc_auc_score(all_targets, all_predictions)
        return auc_score
    
    def predict(self, model_name, features):
        """预测"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        
        model = self.models[model_name]
        model.eval()
        
        with torch.no_grad():
            features = torch.FloatTensor(features).to(self.device)
            
            if model_name == 'din':
                user_ids = features[:, 0].long()
                item_ids = features[:, 1].long()
                outputs = model(features, user_ids, item_ids)
            else:
                outputs = model(features)
            
            predictions = outputs.cpu().numpy()
        
        return predictions
    
    def save_models(self, save_dir='models'):
        """保存所有模型"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            torch.save(model.state_dict(), os.path.join(save_dir, f'{model_name}_model.pth'))
        
        print(f"所有模型已保存到 {save_dir} 目录")
    
    def load_models(self, load_dir='models'):
        """加载所有模型"""
        import os
        
        for model_name in self.models.keys():
            model_path = os.path.join(load_dir, f'{model_name}_model.pth')
            if os.path.exists(model_path):
                self.models[model_name].load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"已加载 {model_name} 模型")

if __name__ == "__main__":
    # 测试深度学习模型
    from data_preprocessing import create_sample_data
    
    # 创建示例数据
    sample_data = create_sample_data(n_samples=1000)
    
    # 准备数据
    feature_cols = [col for col in sample_data.columns if col != 'target']
    dataset = RecommendationDataset(sample_data, feature_cols)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 初始化深度学习模型管理器
    dl_models = DeepLearningModels()
    
    # 创建DCN V2模型
    input_dim = len(feature_cols)
    dcn_model, dcn_optimizer = dl_models.create_dcn_v2_model(input_dim)
    
    print("深度学习模型创建成功！")
    print(f"DCN V2模型参数数量: {sum(p.numel() for p in dcn_model.parameters())}")
    
    # 简单测试训练
    print("开始测试训练...")
    train_losses, val_aucs = dl_models.train_model('dcn_v2', data_loader, epochs=2)
    print("测试训练完成！")