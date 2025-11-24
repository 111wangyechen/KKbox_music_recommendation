#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KKBOX 数据处理脚本
只运行数据处理部分，不进行模型训练
"""

import os
import sys
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class DataProcessor:
    def __init__(self):
        self.sample_size = 100000
        self.train_data = None
        self.members_data = None
        self.transactions_data = None
        self.user_logs_data = None
        self.merged_data = None
        self.processed_data = None
        
    def load_all_data(self):
        """加载所有数据文件"""
        print("📂 开始加载数据...")
        
        try:
            # 加载训练数据
            print("   加载训练数据...")
            train_path = '../datasets/data/raw/train.csv'
            if os.path.exists(train_path):
                self.train_data = pd.read_csv(train_path)
                print(f"   ✅ 训练数据加载成功: {self.train_data.shape}")
            else:
                print(f"   ❌ 训练数据文件不存在: {train_path}")
                return False
            
            # 加载会员数据
            print("   加载会员数据...")
            members_path = '../datasets/data/raw/members.csv'
            if os.path.exists(members_path):
                self.members_data = pd.read_csv(members_path)
                print(f"   ✅ 会员数据加载成功: {self.members_data.shape}")
            else:
                print(f"   ❌ 会员数据文件不存在: {members_path}")
                return False
            
            # 加载交易数据（采样）- 文件不存在，跳过
            print("   跳过交易数据（文件不存在）...")
            self.transactions_data = None
            
            # 加载用户日志数据（采样）- 文件不存在，跳过
            print("   跳过用户日志数据（文件不存在）...")
            self.user_logs_data = None
            
            print(f"✅ 所有数据加载完成")
            return True
            
        except Exception as e:
            print(f"❌ 数据加载失败: {str(e)}")
            return False
    
    def merge_data(self):
        """合并数据"""
        print("\n🔄 开始合并数据...")
        
        try:
            # 采样训练数据
            if len(self.train_data) > self.sample_size:
                self.train_data = self.train_data.sample(n=self.sample_size, random_state=42)
                print(f"   采样训练数据至: {self.train_data.shape}")
            
            # 合并训练数据和会员数据
            print("   合并训练数据和会员数据...")
            merged_data = self.train_data.merge(self.members_data, on='msno', how='left')
            print(f"   合并后数据形状: {merged_data.shape}")
            
            # 合并交易数据统计信息（如果存在）
            if self.transactions_data is not None:
                print("   合并交易数据统计信息...")
                trans_stats = self.transactions_data.groupby('msno').agg({
                    'payment_plan_days': ['mean', 'std'],
                    'plan_list_price': ['mean', 'std'],
                    'actual_amount_paid': ['mean', 'std'],
                    'is_auto_renew': ['mean', 'sum'],
                    'transaction_date': 'count'
                }).reset_index()
                
                # 扁平化列名
                trans_stats.columns = ['msno'] + [f'trans_{col[0]}_{col[1]}' for col in trans_stats.columns[1:]]
                
                merged_data = merged_data.merge(trans_stats, on='msno', how='left')
                print(f"   合并交易数据后形状: {merged_data.shape}")
            else:
                print("   跳过交易数据合并")
            
            # 合并用户日志统计信息（如果存在）
            if self.user_logs_data is not None:
                print("   合并用户日志统计信息...")
                log_stats = self.user_logs_data.groupby('msno').agg({
                    'num_25': 'mean',
                    'num_50': 'mean',
                    'num_75': 'mean',
                    'num_985': 'mean',
                    'num_100': 'mean',
                    'num_unq': 'mean',
                    'total_secs': 'mean'
                }).reset_index()
                
                merged_data = merged_data.merge(log_stats, on='msno', how='left')
                print(f"   合并用户日志数据后形状: {merged_data.shape}")
            else:
                print("   跳过用户日志数据合并")
            
            self.merged_data = merged_data
            print("✅ 数据合并完成")
            return True
            
        except Exception as e:
            print(f"❌ 数据合并失败: {str(e)}")
            return False
    
    def clean_data(self):
        """数据清洗"""
        print("\n🧹 开始数据清洗...")
        
        try:
            data = self.merged_data.copy()
            
            # 处理缺失值
            print("   处理缺失值...")
            # 数值列用中位数填充
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
            
            # 分类列用众数填充
            categorical_columns = data.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].mode()[0] if not data[col].mode().empty else 'unknown', inplace=True)
            
            # 处理日期列
            print("   处理日期列...")
            date_columns = ['registration_init_time', 'expiration_date']
            for col in date_columns:
                if col in data.columns:
                    data[col] = pd.to_datetime(data[col], format='%Y%m%d', errors='coerce')
                    # 计算天数差作为特征
                    if col == 'registration_init_time':
                        data['registration_days'] = (pd.Timestamp.now() - data[col]).dt.days
                    elif col == 'expiration_date':
                        data['expiration_days'] = (data[col] - pd.Timestamp.now()).dt.days
            
            # 删除原始日期列
            data.drop(columns=date_columns, inplace=True, errors='ignore')
            
            # 处理异常值
            print("   处理异常值...")
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if col != 'msno':  # 不处理用户ID
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    data[col] = np.clip(data[col], lower_bound, upper_bound)
            
            # 删除重复行
            print("   删除重复行...")
            data.drop_duplicates(inplace=True)
            
            self.merged_data = data
            print(f"✅ 数据清洗完成，数据形状: {data.shape}")
            return True
            
        except Exception as e:
            print(f"❌ 数据清洗失败: {str(e)}")
            return False
    
    def feature_engineering(self):
        """特征工程"""
        print("\n⚙️ 开始特征工程...")
        
        try:
            data = self.merged_data.copy()
            
            # 删除不需要的列
            drop_columns = ['msno']  # 用户ID不需要用于训练
            data.drop(columns=drop_columns, inplace=True, errors='ignore')
            
            # 处理分类变量编码
            print("   处理分类变量...")
            categorical_columns = data.select_dtypes(include=['object']).columns
            
            # 保存编码器
            encoders = {}
            
            for col in categorical_columns:
                if data[col].nunique() < 50:  # 只处理唯一值较少的分类变量
                    # 使用标签编码
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    data[col] = le.fit_transform(data[col].astype(str))
                    encoders[col] = le
                else:
                    # 唯一值太多的列删除
                    data.drop(columns=[col], inplace=True)
            
            # 保存编码器
            os.makedirs('../results', exist_ok=True)
            with open('../results/label_encoders.pkl', 'wb') as f:
                pickle.dump(encoders, f)
            
            # 特征缩放
            print("   特征缩放...")
            from sklearn.preprocessing import StandardScaler
            
            # 分离特征和目标变量
            if 'is_churn' in data.columns:
                target = data['is_churn']
                features = data.drop('is_churn', axis=1)
            else:
                print("   ❌ 未找到目标变量 'is_churn'")
                return False
            
            # 标准化特征
            scaler = StandardScaler()
            feature_columns = features.columns
            features_scaled = scaler.fit_transform(features)
            features_scaled = pd.DataFrame(features_scaled, columns=feature_columns)
            
            # 保存缩放器
            with open('../results/scaler.pkl', 'wb') as f:
                pickle.dump(scaler, f)
            
            # 重新组合数据
            features_scaled['target'] = target.values
            self.processed_data = features_scaled
            
            print(f"✅ 特征工程完成，处理后数据形状: {self.processed_data.shape}")
            print(f"   特征数量: {len(feature_columns)}")
            print(f"   目标变量分布: {target.mean():.3f}")
            
            return True
            
        except Exception as e:
            print(f"❌ 特征工程失败: {str(e)}")
            return False
    
    def save_processed_data(self):
        """保存处理后的数据"""
        print("\n💾 保存处理后的数据...")
        
        try:
            os.makedirs('../results', exist_ok=True)
            
            # 保存处理后的数据
            with open('../results/processed_data.pkl', 'wb') as f:
                pickle.dump(self.processed_data, f)
            
            print(f"✅ 处理后的数据已保存: {self.processed_data.shape}")
            return True
            
        except Exception as e:
            print(f"❌ 保存数据失败: {str(e)}")
            return False
    
    def run_processing_pipeline(self):
        """运行完整的数据处理流程"""
        print("🚀 开始数据处理流程...")
        
        try:
            # 1. 加载数据
            if not self.load_all_data():
                return False
            
            # 2. 合并数据
            if not self.merge_data():
                return False
            
            # 3. 数据清洗
            if not self.clean_data():
                return False
            
            # 4. 特征工程
            if not self.feature_engineering():
                return False
            
            # 5. 保存数据
            if not self.save_processed_data():
                return False
            
            print("\n" + "="*60)
            print("✅ 数据处理流程完成!")
            print("="*60)
            print(f"📊 最终数据形状: {self.processed_data.shape}")
            print(f"📁 结果保存在: ../results/")
            
            return True
            
        except Exception as e:
            print(f"\n❌ 数据处理流程失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    processor = DataProcessor()
    processor.run_processing_pipeline()