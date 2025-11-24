#!/usr/bin/env python3
"""
KKBOX Data Engineering and Model Training Pipeline
数据工程与模型训练完整流程
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

class KKBOXDataPipeline:
    def __init__(self, config_path="config/config.json"):
        """初始化数据管道"""
        self.config = self.load_config(config_path)
        self.data_dir = self.config['data']['train_path'].replace('/train.csv', '')
        self.sample_size = self.config['data']['sample_size']
        self.data = {}
        self.processed_data = None
        self.models = {}
        self.results = {}
        
        # 创建输出目录
        os.makedirs('../results', exist_ok=True)
        os.makedirs('../results/models', exist_ok=True)
        os.makedirs('../results/reports', exist_ok=True)
        os.makedirs('../results/visualizations', exist_ok=True)
        
        print(f"🔧 KKBOX数据管道初始化完成 (采样大小: {self.sample_size})")
    
    def load_config(self, config_path):
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_data_sampled(self, file_path, sample_size=None):
        """加载数据的采样版本"""
        if sample_size is None:
            sample_size = self.sample_size
            
        print(f"📂 加载 {os.path.basename(file_path)} (采样: {sample_size})...")
        
        # 首先获取总行数
        total_rows = sum(1 for line in open(file_path, 'r', encoding='utf-8')) - 1
        
        if total_rows <= sample_size:
            return pd.read_csv(file_path)
        
        # 计算采样间隔
        skip_rows = np.random.choice(total_rows, sample_size, replace=False)
        skip_rows = sorted(skip_rows)
        
        # 读取采样数据
        df = pd.read_csv(file_path, skiprows=skip_rows)
        return df
    
    def load_all_data(self):
        """加载所有数据文件"""
        print("\n🚀 开始加载数据...")
        
        files = {
            'train': 'train.csv',
            'test': 'test.csv', 
            'songs': 'songs.csv',
            'members': 'members.csv',
            'song_extra_info': 'song_extra_info.csv'
        }
        
        for name, file in files.items():
            file_path = os.path.join(self.data_dir, file)
            if os.path.exists(file_path):
                if name == 'train':
                    self.data[name] = self.load_data_sampled(file_path, self.sample_size)
                else:
                    self.data[name] = pd.read_csv(file_path)
                print(f"✅ {name}: {self.data[name].shape}")
            else:
                print(f"❌ 文件不存在: {file_path}")
    
    def merge_data(self):
        """合并数据"""
        print("\n🔗 合并数据...")
        
        train_df = self.data['train'].copy()
        
        # 合并用户信息
        if 'members' in self.data:
            train_df = train_df.merge(self.data['members'], on='msno', how='left')
            print(f"✅ 合并用户信息: {train_df.shape}")
        
        # 合并歌曲信息
        if 'songs' in self.data:
            train_df = train_df.merge(self.data['songs'], on='song_id', how='left')
            print(f"✅ 合并歌曲信息: {train_df.shape}")
        
        # 合并歌曲额外信息
        if 'song_extra_info' in self.data:
            train_df = train_df.merge(self.data['song_extra_info'], on='song_id', how='left')
            print(f"✅ 合并歌曲额外信息: {train_df.shape}")
        
        self.processed_data = train_df
        return train_df
    
    def clean_data(self):
        """数据清洗"""
        print("\n🧹 数据清洗...")
        
        df = self.processed_data.copy()
        
        # 1. 处理缺失值
        print("🔍 处理缺失值...")
        missing_before = df.isnull().sum().sum()
        
        # 数值型特征用中位数填充
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
        
        # 类别型特征用众数填充
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'unknown'
                df[col].fillna(mode_val, inplace=True)
        
        missing_after = df.isnull().sum().sum()
        print(f"✅ 缺失值处理: {missing_before} → {missing_after}")
        
        # 2. 特征编码
        print("🏷️ 特征编码...")
        
        # 对类别型特征进行标签编码
        label_encoders = {}
        categorical_features = ['source_system_tab', 'source_screen_name', 'source_type', 'gender', 'genre_ids']
        
        for feature in categorical_features:
            if feature in df.columns:
                le = LabelEncoder()
                df[feature] = le.fit_transform(df[feature].astype(str))
                label_encoders[feature] = le
        
        # 保存标签编码器
        import pickle
        with open('../results/label_encoders.pkl', 'wb') as f:
            pickle.dump(label_encoders, f)
        
        self.processed_data = df
        return df
    
    def feature_engineering(self):
        """特征工程"""
        print("\n⚡ 特征工程...")
        
        df = self.processed_data.copy()
        
        # 1. 时间特征
        if 'registration_init_time' in df.columns:
            df['registration_year'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d', errors='coerce').dt.year
            df['registration_month'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d', errors='coerce').dt.month
        
        if 'expiration_date' in df.columns:
            df['expiration_year'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d', errors='coerce').dt.year
            df['expiration_month'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d', errors='coerce').dt.month
        
        # 2. 歌曲时长特征
        if 'song_length' in df.columns:
            df['song_length_minutes'] = df['song_length'] / 60000  # 转换为分钟
        
        # 3. 删除不需要的列
        columns_to_drop = ['msno', 'song_id', 'artist_name', 'composer', 'lyricist', 'name', 'isrc']
        existing_columns = [col for col in columns_to_drop if col in df.columns]
        df = df.drop(columns=existing_columns)
        
        print(f"✅ 特征工程完成: {df.shape}")
        
        self.processed_data = df
        return df
    
    def split_data(self):
        """划分训练集和测试集"""
        print("\n📊 划分数据集...")
        
        df = self.processed_data.copy()
        
        # 分离特征和目标变量
        X = df.drop('target', axis=1)
        y = df['target']
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.3, 
            random_state=42, 
            stratify=y
        )
        
        print(f"✅ 数据划分完成:")
        print(f"  训练集: {X_train.shape}")
        print(f"  测试集: {X_test.shape}")
        
        # 标准化数值特征
        scaler = StandardScaler()
        numeric_columns = X_train.select_dtypes(include=[np.number]).columns
        
        X_train[numeric_columns] = scaler.fit_transform(X_train[numeric_columns])
        X_test[numeric_columns] = scaler.transform(X_test[numeric_columns])
        
        # 保存标准化器
        import pickle
        with open('../results/scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        return X_train, X_test, y_train, y_test
    
    def build_dcn_v2_model(self, input_dim):
        """构建DCN V2模型"""
        import tensorflow as tf
        from tensorflow.keras import layers, Model
        
        # 输入层
        inputs = layers.Input(shape=(input_dim,), name='features')
        
        # 嵌入层维度
        embedding_dim = 16
        
        # Deep部分
        deep_input = inputs
        for units in [256, 128, 64]:
            deep_input = layers.Dense(units, activation='relu')(deep_input)
            deep_input = layers.BatchNormalization()(deep_input)
            deep_input = layers.Dropout(0.3)(deep_input)
        
        # Cross部分
        cross_input = inputs
        cross_layers = []
        for i in range(6):  # 6层cross network
            cross_input = layers.Dense(input_dim, use_bias=True)(cross_input)
            cross_input = layers.Multiply()([cross_input, inputs])
            cross_input = layers.BatchNormalization()(cross_input)
            cross_layers.append(cross_input)
        
        cross_output = cross_layers[-1]
        
        # 合并Deep和Cross部分
        combined = layers.Concatenate()([deep_input, cross_output])
        
        # 输出层
        output = layers.Dense(1, activation='sigmoid')(combined)
        
        model = Model(inputs=inputs, outputs=output)
        
        # 使用专门针对CTR预测的优化器和损失函数
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['auc', 'accuracy']
        )
        
        return model
    
    def build_din_model(self, input_dim):
        """构建DIN模型"""
        import tensorflow as tf
        from tensorflow.keras import layers, Model
        
        # 输入层
        inputs = layers.Input(shape=(input_dim,), name='features')
        
        # 嵌入层
        embedding_dim = 32
        embedded = layers.Dense(embedding_dim, activation='relu')(inputs)
        
        # Attention机制
        attention = layers.Dense(embedding_dim, activation='tanh')(embedded)
        attention = layers.Dense(1, activation='softmax')(attention)
        attended = layers.Multiply()([embedded, attention])
        
        # MLP部分
        mlp = attended
        for units in [256, 128, 64]:
            mlp = layers.Dense(units, activation='relu')(mlp)
            mlp = layers.BatchNormalization()(mlp)
            mlp = layers.Dropout(0.3)(mlp)
        
        # 输出层
        output = layers.Dense(1, activation='sigmoid')(mlp)
        
        model = Model(inputs=inputs, outputs=output)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['auc', 'accuracy']
        )
        
        return model
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """训练多个模型"""
        print("\n🤖 开始模型训练...")
        
        # 1. LightGBM
        print("\n📊 训练 LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            random_state=42,
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6
        )
        lgb_model.fit(X_train, y_train)
        self.models['LightGBM'] = lgb_model
        
        # 2. Logistic Regression
        print("\n📊 训练 Logistic Regression...")
        lr_model = LogisticRegression(
            random_state=42,
            max_iter=1000
        )
        lr_model.fit(X_train, y_train)
        self.models['Logistic Regression'] = lr_model
        
        # 3. DCN V2模型
        print("\n📊 训练 DCN V2...")
        input_dim = X_train.shape[1]
        dcn_model = self.build_dcn_v2_model(input_dim)
        
        # 训练DCN V2
        dcn_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=20,
            batch_size=256,
            verbose=1
        )
        self.models['DCN V2'] = dcn_model
        
        # 4. DIN模型
        print("\n📊 训练 DIN...")
        din_model = self.build_din_model(input_dim)
        
        # 训练DIN
        din_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=20,
            batch_size=256,
            verbose=1
        )
        self.models['DIN'] = din_model
        
        print("✅ 模型训练完成")
    
    def evaluate_models(self, X_test, y_test):
        """评估所有模型"""
        print("\n📈 评估模型性能...")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n🔍 评估 {name}...")
            
            if name in ['DCN V2', 'DIN']:
                # 深度学习模型评估
                import tensorflow as tf
                y_pred_proba = model.predict(X_test, verbose=0).flatten()
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                # 传统机器学习模型评估
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # 计算指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  AUC: {auc:.4f}")
        
        self.results = results
        return results
    
    def create_comparison_visualization(self, y_test):
        """创建模型对比可视化"""
        print("\n🎨 生成模型对比可视化...")
        
        # 1. 性能指标对比
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        models = list(self.results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        # AUC对比
        ax1 = axes[0, 0]
        auc_scores = [self.results[model]['auc'] for model in models]
        bars = ax1.bar(models, auc_scores, color='skyblue')
        ax1.set_title('AUC Score Comparison')
        ax1.set_ylabel('AUC Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, score in zip(bars, auc_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center', va='bottom')
        
        # 所有指标对比
        ax2 = axes[0, 1]
        x = np.arange(len(models))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            values = [self.results[model][metric] for model in models]
            ax2.bar(x + i*width, values, width, label=metric.capitalize())
        
        ax2.set_title('All Metrics Comparison')
        ax2.set_ylabel('Score')
        ax2.set_xlabel('Models')
        ax2.set_xticks(x + width * 2)
        ax2.set_xticklabels(models, rotation=45)
        ax2.legend()
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # ROC曲线对比
        ax3 = axes[1, 0]
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (model_name, result) in enumerate(self.results.items()):
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            auc_score = result['auc']
            ax3.plot(fpr, tpr, color=colors[i % len(colors)], 
                    label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)
        
        ax3.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax3.set_title('ROC Curves Comparison')
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 性能雷达图
        ax4 = axes[1, 1]
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        for i, model_name in enumerate(models):
            values = [self.results[model_name][metric] for metric in metrics]
            values += values[:1]  # 闭合图形
            ax4.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax4.fill(angles, values, alpha=0.1)
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(metrics)
        ax4.set_title('Performance Radar Chart')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig('../results/visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ 模型对比可视化已保存")
    
    def select_best_model(self):
        """选择最佳模型"""
        print("\n🏆 选择最佳模型...")
        
        # 基于AUC选择最佳模型
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['auc'])
        best_model = self.models[best_model_name]
        best_score = self.results[best_model_name]['auc']
        
        print(f"🥇 最佳模型: {best_model_name}")
        print(f"📊 AUC Score: {best_score:.4f}")
        
        # 保存最佳模型
        import pickle
        with open('../results/models/best_model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        
        with open('../results/models/best_model_info.json', 'w', encoding='utf-8') as f:
            json.dump({
                'model_name': best_model_name,
                'best_score': best_score,
                'all_metrics': self.results[best_model_name]
            }, f, indent=2, ensure_ascii=False)
        
        return best_model_name, best_model, best_score
    
    def save_models(self):
        """保存训练好的模型"""
        print("\n💾 保存模型...")
        
        import joblib
        import tensorflow as tf
        
        for name, model in self.models.items():
            if name in ['DCN V2', 'DIN']:
                # 保存TensorFlow模型
                model.save(f'../results/models/{name.lower().replace(" ", "_")}_model.h5')
                print(f"✅ {name} 模型已保存为H5格式")
            else:
                # 保存sklearn模型
                joblib.dump(model, f'../results/models/{name.lower().replace(" ", "_")}_model.pkl')
                print(f"✅ {name} 模型已保存为PKL格式")
    
    def generate_final_report(self):
        """生成最终报告"""
        print("\n📋 生成最终报告...")
        
        report = {
            "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "数据集信息": {
                "原始数据大小": self.sample_size,
                "处理后数据大小": self.processed_data.shape if self.processed_data is not None else None,
                "特征数量": self.processed_data.shape[1] - 1 if self.processed_data is not None else None
            },
            "模型性能对比": {}
        }
        
        for model_name, result in self.results.items():
            report["模型性能对比"][model_name] = {
                "准确率": result['accuracy'],
                "精确率": result['precision'],
                "召回率": result['recall'],
                "F1分数": result['f1'],
                "AUC": result['auc']
            }
        
        # 找出最佳模型
        best_model_name = max(report["模型性能对比"].keys(), 
                            key=lambda x: report["模型性能对比"][x]["AUC"])
        
        report["最佳模型"] = {
            "模型名称": best_model_name,
            "AUC分数": report["模型性能对比"][best_model_name]["AUC"],
            "所有指标": report["模型性能对比"][best_model_name]
        }
        
        # 保存报告
        with open('../results/reports/final_model_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print("✅ 最终报告已生成")
        return report
    
    def run_complete_pipeline(self):
        """运行完整的数据工程和模型训练流程"""
        print("🚀 开始完整的KKBOX数据工程和模型训练流程...")
        
        try:
            # 1. 加载数据
            self.load_all_data()
            
            # 2. 合并数据
            self.merge_data()
            
            # 3. 数据清洗
            self.clean_data()
            
            # 4. 特征工程
            self.feature_engineering()
            
            # 5. 划分数据
            X_train, X_test, y_train, y_test = self.split_data()
            
            # 6. 训练模型
            self.train_models(X_train, X_test, y_train, y_test)
            
            # 7. 评估模型
            self.evaluate_models(X_test, y_test)
            
            # 8. 创建可视化
            self.create_comparison_visualization(y_test)
            
            # 9. 选择最佳模型
            best_model_name, best_model, best_score = self.select_best_model()
            
            # 10. 生成报告
            report = self.generate_final_report()
            
            print("\n" + "="*60)
            print("✅ 完整流程执行成功!")
            print("="*60)
            print(f"🏆 最佳模型: {best_model_name}")
            print(f"📊 AUC Score: {best_score:.4f}")
            print(f"📁 结果保存在: ../results/")
            
            return report
            
        except Exception as e:
            print(f"\n❌ 流程执行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

if __name__ == "__main__":
    pipeline = KKBOXDataPipeline()
    report = pipeline.run_complete_pipeline()