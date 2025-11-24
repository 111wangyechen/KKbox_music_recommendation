"""
高级特征工程模块 / Advanced Feature Engineering Module
用于KKBOX音乐推荐系统的特征创建和优化
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureEngineer:
    """
    高级特征工程类，实现多种特征创建策略
    Advanced Feature Engineering Class implementing multiple feature creation strategies
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scalers = {}
        self.feature_names = []
        
    def create_temporal_features(self, df, date_columns):
        """
        创建时序特征 / Create temporal features
        
        Args:
            df: 输入数据框
            date_columns: 日期列名列表
            
        Returns:
            df_with_temporal: 包含时序特征的数据框
        """
        df_temporal = df.copy()
        
        for col in date_columns:
            if col in df_temporal.columns:
                # 转换为datetime类型
                df_temporal[col] = pd.to_datetime(df_temporal[col])
                
                # 基础时序特征
                df_temporal[f'{col}_year'] = df_temporal[col].dt.year
                df_temporal[f'{col}_month'] = df_temporal[col].dt.month
                df_temporal[f'{col}_day'] = df_temporal[col].dt.day
                df_temporal[f'{col}_dayofweek'] = df_temporal[col].dt.dayofweek
                df_temporal[f'{col}_hour'] = df_temporal[col].dt.hour
                df_temporal[f'{col}_quarter'] = df_temporal[col].dt.quarter
                
                # 高级时序特征
                df_temporal[f'{col}_is_weekend'] = (df_temporal[col].dt.dayofweek >= 5).astype(int)
                df_temporal[f'{col}_is_month_start'] = df_temporal[col].dt.is_month_start.astype(int)
                df_temporal[f'{col}_is_month_end'] = df_temporal[col].dt.is_month_end.astype(int)
                
                # 周期性特征（正弦余弦编码）
                df_temporal[f'{col}_month_sin'] = np.sin(2 * np.pi * df_temporal[f'{col}_month'] / 12)
                df_temporal[f'{col}_month_cos'] = np.cos(2 * np.pi * df_temporal[f'{col}_month'] / 12)
                df_temporal[f'{col}_day_sin'] = np.sin(2 * np.pi * df_temporal[f'{col}_day'] / 31)
                df_temporal[f'{col}_day_cos'] = np.cos(2 * np.pi * df_temporal[f'{col}_day'] / 31)
                df_temporal[f'{col}_hour_sin'] = np.sin(2 * np.pi * df_temporal[f'{col}_hour'] / 24)
                df_temporal[f'{col}_hour_cos'] = np.cos(2 * np.pi * df_temporal[f'{col}_hour'] / 24)
        
        return df_temporal
    
    def create_user_behavior_features(self, train_df, test_df=None):
        """
        创建用户行为特征 / Create user behavior features
        
        Args:
            train_df: 训练数据
            test_df: 测试数据（可选）
            
        Returns:
            train_features, test_features: 增强后的特征数据
        """
        def create_user_features(df):
            df_user = df.copy()
            
            # 用户活跃度特征
            user_stats = df_user.groupby('msno').agg({
                'song_id': 'count',  # 听歌总数
                'target': 'mean',    # 平均重复率
                'song_length': ['mean', 'sum', 'std'],  # 歌曲长度统计
            }).reset_index()
            
            user_stats.columns = ['msno', 'user_song_count', 'user_avg_target', 
                                'user_avg_song_length', 'user_total_song_length', 'user_std_song_length']
            
            # 用户多样性特征
            user_unique_songs = df_user.groupby('msno')['song_id'].nunique().reset_index()
            user_unique_songs.columns = ['msno', 'user_unique_songs']
            
            # 用户时间特征
            if 'registration_init_time' in df_user.columns:
                user_reg_time = df_user.groupby('msno')['registration_init_time'].min().reset_index()
                user_reg_time.columns = ['msno', 'user_registration_time']
                
                # 计算用户活跃天数
                if 'date' in df_user.columns:
                    user_active_days = df_user.groupby('msno')['date'].nunique().reset_index()
                    user_active_days.columns = ['msno', 'user_active_days']
                    
                    # 合并用户特征
                    user_features = user_stats.merge(user_unique_songs, on='msno', how='left')
                    user_features = user_features.merge(user_reg_time, on='msno', how='left')
                    user_features = user_features.merge(user_active_days, on='msno', how='left')
                    
                    # 计算用户活跃度指标
                    user_features['user_songs_per_day'] = user_features['user_song_count'] / user_features['user_active_days']
                    user_features['user_diversity_ratio'] = user_features['user_unique_songs'] / user_features['user_song_count']
                else:
                    user_features = user_stats.merge(user_unique_songs, on='msno', how='left')
                    user_features = user_features.merge(user_reg_time, on='msno', how='left')
                    user_features['user_diversity_ratio'] = user_features['user_unique_songs'] / user_features['user_song_count']
            
            return user_features
        
        # 创建训练集用户特征
        train_user_features = create_user_features(train_df)
        train_enhanced = train_df.merge(train_user_features, on='msno', how='left')
        
        # 创建测试集用户特征（如果提供）
        if test_df is not None:
            test_user_features = create_user_features(test_df)
            test_enhanced = test_df.merge(test_user_features, on='msno', how='left')
            return train_enhanced, test_enhanced
        
        return train_enhanced
    
    def create_song_features(self, train_df, test_df=None):
        """
        创建歌曲特征 / Create song features
        
        Args:
            train_df: 训练数据
            test_df: 测试数据（可选）
            
        Returns:
            train_features, test_features: 增强后的特征数据
        """
        def create_song_features_internal(df):
            df_song = df.copy()
            
            # 歌曲流行度特征
            song_stats = df_song.groupby('song_id').agg({
                'msno': 'count',      # 播放次数
                'target': 'mean',     # 重复率
                'song_length': 'mean', # 平均歌曲长度
            }).reset_index()
            
            song_stats.columns = ['song_id', 'song_play_count', 'song_repeat_rate', 'song_avg_length']
            
            # 歌曲用户多样性
            song_unique_users = df_song.groupby('song_id')['msno'].nunique().reset_index()
            song_unique_users.columns = ['song_id', 'song_unique_users']
            
            # 合并歌曲特征
            song_features = song_stats.merge(song_unique_users, on='song_id', how='left')
            
            # 计算歌曲吸引力指标
            song_features['song_user_ratio'] = song_features['song_unique_users'] / song_features['song_play_count']
            song_features['song_popularity_score'] = song_features['song_play_count'] * song_features['song_repeat_rate']
            
            return song_features
        
        # 创建训练集歌曲特征
        train_song_features = create_song_features_internal(train_df)
        train_enhanced = train_df.merge(train_song_features, on='song_id', how='left')
        
        # 创建测试集歌曲特征（如果提供）
        if test_df is not None:
            test_song_features = create_song_features_internal(test_df)
            test_enhanced = test_df.merge(test_song_features, on='song_id', how='left')
            return train_enhanced, test_enhanced
        
        return train_enhanced
    
    def create_interaction_features(self, df):
        """
        创建交互特征 / Create interaction features
        
        Args:
            df: 输入数据框
            
        Returns:
            df_with_interactions: 包含交互特征的数据框
        """
        df_interactions = df.copy()
        
        # 数值特征交互
        numeric_features = df_interactions.select_dtypes(include=[np.number]).columns
        
        # 创建重要的交互特征
        if 'song_length' in df_interactions.columns and 'user_song_count' in df_interactions.columns:
            df_interactions['length_user_count_interaction'] = df_interactions['song_length'] * df_interactions['user_song_count']
        
        if 'song_play_count' in df_interactions.columns and 'user_avg_target' in df_interactions.columns:
            df_interactions['popularity_user_preference_interaction'] = df_interactions['song_play_count'] * df_interactions['user_avg_target']
        
        # 比例特征
        if 'user_unique_songs' in df_interactions.columns and 'user_song_count' in df_interactions.columns:
            df_interactions['user_exploration_ratio'] = df_interactions['user_unique_songs'] / (df_interactions['user_song_count'] + 1)
        
        if 'song_unique_users' in df_interactions.columns and 'song_play_count' in df_interactions.columns:
            df_interactions['song_broad_appeal_ratio'] = df_interactions['song_unique_users'] / (df_interactions['song_play_count'] + 1)
        
        return df_interactions
    
    def create_audio_features(self, df):
        """
        创建音频相关特征（模拟） / Create audio-related features (simulated)
        
        Args:
            df: 输入数据框
            
        Returns:
            df_with_audio: 包含音频特征的数据框
        """
        df_audio = df.copy()
        
        # 模拟音频特征（在实际应用中，这些特征来自音频分析）
        if 'song_length' in df_audio.columns:
            # 基于歌曲长度创建模拟音频特征
            df_audio['tempo'] = np.random.uniform(60, 200, size=len(df_audio))  # BPM
            df_audio['energy'] = np.random.uniform(0, 1, size=len(df_audio))   # 能量
            df_audio['danceability'] = np.random.uniform(0, 1, size=len(df_audio))  # 舞蹈性
            df_audio['valence'] = np.random.uniform(0, 1, size=len(df_audio))   # 情感倾向
            df_audio['acousticness'] = np.random.uniform(0, 1, size=len(df_audio))  # 原声性
            
            # 基于长度的音频特征调整
            df_audio['tempo_category'] = pd.cut(df_audio['tempo'], 
                                               bins=[0, 90, 120, 150, 200], 
                                               labels=['slow', 'medium', 'fast', 'very_fast'])
            
            # 音频特征组合
            df_audio['audio_energy_score'] = df_audio['energy'] * df_audio['danceability']
            df_audio['audio_mood_score'] = df_audio['valence'] * df_audio['danceability']
        
        return df_audio
    
    def create_cross_features(self, df):
        """
        创建交叉特征 / Create cross features
        
        Args:
            df: 输入数据框
            
        Returns:
            df_with_cross: 包含交叉特征的数据框
        """
        df_cross = df.copy()
        
        # 用户-歌曲交叉特征
        if 'user_avg_target' in df_cross.columns and 'song_repeat_rate' in df_cross.columns:
            df_cross['user_song_match_score'] = df_cross['user_avg_target'] * df_cross['song_repeat_rate']
        
        # 时间-行为交叉特征
        if 'hour' in df_cross.columns and 'user_song_count' in df_cross.columns:
            df_cross['hour_activity_interaction'] = df_cross['hour'] * np.log1p(df_cross['user_song_count'])
        
        # 流行度-多样性交叉特征
        if 'song_popularity_score' in df_cross.columns and 'user_diversity_ratio' in df_cross.columns:
            df_cross['popularity_diversity_balance'] = df_cross['song_popularity_score'] * df_cross['user_diversity_ratio']
        
        return df_cross
    
    def encode_categorical_features(self, df, categorical_columns, fit=True):
        """
        编码分类特征 / Encode categorical features
        
        Args:
            df: 输入数据框
            categorical_columns: 分类列名列表
            fit: 是否拟合编码器
            
        Returns:
            df_encoded: 编码后的数据框
        """
        df_encoded = df.copy()
        
        for col in categorical_columns:
            if col in df_encoded.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # 处理未见过的类别
                        unique_values = set(df_encoded[col].astype(str).unique())
                        known_values = set(self.label_encoders[col].classes_)
                        
                        # 为未见过的类别分配特殊值
                        unknown_values = unique_values - known_values
                        if unknown_values:
                            df_encoded[col] = df_encoded[col].astype(str).map(
                                lambda x: x if x in known_values else 'UNKNOWN'
                            )
                            
                            # 如果'UNKNOWN'不在编码器中，添加它
                            if 'UNKNOWN' not in known_values:
                                self.label_encoders[col].classes_ = np.append(
                                    self.label_encoders[col].classes_, 'UNKNOWN'
                                )
                        
                        df_encoded[col] = self.label_encoders[col].transform(df_encoded[col].astype(str))
        
        return df_encoded
    
    def scale_numerical_features(self, df, numerical_columns, fit=True):
        """
        缩放数值特征 / Scale numerical features
        
        Args:
            df: 输入数据框
            numerical_columns: 数值列名列表
            fit: 是否拟合缩放器
            
        Returns:
            df_scaled: 缩放后的数据框
        """
        df_scaled = df.copy()
        
        for col in numerical_columns:
            if col in df_scaled.columns:
                if fit:
                    if col not in self.scalers:
                        self.scalers[col] = StandardScaler()
                    df_scaled[col] = self.scalers[col].fit_transform(df_scaled[[col]])
                else:
                    if col in self.scalers:
                        df_scaled[col] = self.scalers[col].transform(df_scaled[[col]])
        
        return df_scaled
    
    def create_polynomial_features(self, df, numerical_columns, degree=2):
        """
        创建多项式特征 / Create polynomial features
        
        Args:
            df: 输入数据框
            numerical_columns: 数值列名列表
            degree: 多项式度数
            
        Returns:
            df_poly: 包含多项式特征的数据框
        """
        df_poly = df.copy()
        
        # 选择重要的数值特征进行多项式变换
        important_features = [col for col in numerical_columns if col in df_poly.columns]
        
        if len(important_features) >= 2:
            # 创建二阶交互特征
            for i, col1 in enumerate(important_features[:5]):  # 限制前5个重要特征
                for col2 in important_features[i+1:6]:  # 限制前6个特征
                    df_poly[f'{col1}_x_{col2}'] = df_poly[col1] * df_poly[col2]
                    df_poly[f'{col1}_div_{col2}'] = df_poly[col1] / (df_poly[col2] + 1e-8)
        
        return df_poly
    
    def feature_selection(self, df, target_column, correlation_threshold=0.95):
        """
        特征选择 / Feature selection
        
        Args:
            df: 输入数据框
            target_column: 目标列名
            correlation_threshold: 相关性阈值
            
        Returns:
            df_selected: 选择后的数据框
            selected_features: 选择的特征列表
        """
        # 移除高相关性特征
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col != target_column]
        
        if len(numerical_cols) > 0:
            # 计算相关性矩阵
            corr_matrix = df[numerical_cols].corr().abs()
            
            # 找到高相关性特征对
            upper_triangle = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            
            # 移除高相关性特征
            to_remove = [column for column in upper_triangle.columns 
                        if any(upper_triangle[column] > correlation_threshold)]
            
            df_selected = df.drop(columns=to_remove)
            selected_features = [col for col in df_selected.columns if col != target_column]
        else:
            df_selected = df
            selected_features = [col for col in df.columns if col != target_column]
        
        return df_selected, selected_features
    
    def transform_pipeline(self, train_df, test_df=None, config=None):
        """
        完整的特征工程流水线 / Complete feature engineering pipeline
        
        Args:
            train_df: 训练数据
            test_df: 测试数据（可选）
            config: 配置参数
            
        Returns:
            train_processed, test_processed: 处理后的数据
        """
        if config is None:
            config = {
                'date_columns': ['registration_init_time', 'expiration_date'],
                'categorical_columns': ['msno', 'song_id', 'source_system_tab', 
                                       'source_screen_name', 'source_type', 'genre_ids'],
                'numerical_columns': ['song_length', 'bd'],
                'create_temporal': True,
                'create_user_behavior': True,
                'create_song_features': True,
                'create_audio_features': True,
                'create_interactions': True,
                'create_cross_features': True,
                'create_polynomial': True,
                'feature_selection': True
            }
        
        print("开始高级特征工程...")
        
        # 1. 创建时序特征
        if config['create_temporal'] and config['date_columns']:
            print("创建时序特征...")
            train_df = self.create_temporal_features(train_df, config['date_columns'])
            if test_df is not None:
                test_df = self.create_temporal_features(test_df, config['date_columns'])
        
        # 2. 创建用户行为特征
        if config['create_user_behavior']:
            print("创建用户行为特征...")
            if test_df is not None:
                train_df, test_df = self.create_user_behavior_features(train_df, test_df)
            else:
                train_df = self.create_user_behavior_features(train_df)
        
        # 3. 创建歌曲特征
        if config['create_song_features']:
            print("创建歌曲特征...")
            if test_df is not None:
                train_df, test_df = self.create_song_features(train_df, test_df)
            else:
                train_df = self.create_song_features(train_df)
        
        # 4. 创建音频特征
        if config['create_audio_features']:
            print("创建音频特征...")
            train_df = self.create_audio_features(train_df)
            if test_df is not None:
                test_df = self.create_audio_features(test_df)
        
        # 5. 创建交互特征
        if config['create_interactions']:
            print("创建交互特征...")
            train_df = self.create_interaction_features(train_df)
            if test_df is not None:
                test_df = self.create_interaction_features(test_df)
        
        # 6. 创建交叉特征
        if config['create_cross_features']:
            print("创建交叉特征...")
            train_df = self.create_cross_features(train_df)
            if test_df is not None:
                test_df = self.create_cross_features(test_df)
        
        # 7. 编码分类特征
        print("编码分类特征...")
        train_df = self.encode_categorical_features(train_df, config['categorical_columns'], fit=True)
        if test_df is not None:
            test_df = self.encode_categorical_features(test_df, config['categorical_columns'], fit=False)
        
        # 8. 创建多项式特征
        if config['create_polynomial']:
            print("创建多项式特征...")
            train_df = self.create_polynomial_features(train_df, config['numerical_columns'])
            if test_df is not None:
                test_df = self.create_polynomial_features(test_df, config['numerical_columns'])
        
        # 9. 特征选择
        if config['feature_selection']:
            print("进行特征选择...")
            train_df, self.feature_names = self.feature_selection(train_df, 'target')
            if test_df is not None:
                # 确保测试集有相同的特征
                missing_features = set(train_df.columns) - set(test_df.columns)
                for feature in missing_features:
                    if feature != 'target':
                        test_df[feature] = 0
                
                extra_features = set(test_df.columns) - set(train_df.columns)
                test_df = test_df.drop(columns=list(extra_features))
        
        # 10. 缩放数值特征
        print("缩放数值特征...")
        numerical_cols = train_df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['target'] + config['categorical_columns']]
        
        train_df = self.scale_numerical_features(train_df, numerical_cols, fit=True)
        if test_df is not None:
            test_df = self.scale_numerical_features(test_df, numerical_cols, fit=False)
        
        print(f"特征工程完成！训练集形状: {train_df.shape}")
        if test_df is not None:
            print(f"测试集形状: {test_df.shape}")
            return train_df, test_df
        
        return train_df

# 使用示例
if __name__ == "__main__":
    # 创建特征工程器
    feature_engineer = AdvancedFeatureEngineer()
    
    # 配置参数
    config = {
        'date_columns': ['registration_init_time', 'expiration_date'],
        'categorical_columns': ['msno', 'song_id', 'source_system_tab', 
                               'source_screen_name', 'source_type', 'genre_ids'],
        'numerical_columns': ['song_length', 'bd'],
        'create_temporal': True,
        'create_user_behavior': True,
        'create_song_features': True,
        'create_audio_features': True,
        'create_interactions': True,
        'create_cross_features': True,
        'create_polynomial': True,
        'feature_selection': True
    }
    
    print("高级特征工程模块已准备就绪！")
    print("主要功能:")
    print("1. 时序特征创建")
    print("2. 用户行为特征工程")
    print("3. 歌曲特征分析")
    print("4. 音频特征模拟")
    print("5. 交互特征生成")
    print("6. 交叉特征创建")
    print("7. 多项式特征")
    print("8. 特征选择和优化")