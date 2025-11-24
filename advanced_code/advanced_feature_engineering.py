"""
高级特征工程模块
实现用户画像构建、歌曲特征提取、交互特征生成等高级特征工程
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureEngineer:
    """高级特征工程类"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.pca_models = {}
        self.clustering_models = {}
        self.feature_importance = {}
        
    def build_user_profile_features(self, df):
        """构建用户画像特征"""
        print("=== 构建用户画像特征 ===")
        
        # 用户活跃度特征
        user_stats = df.groupby('msno').agg({
            'song_id': 'count',  # 听歌总数
            'target': ['sum', 'mean'],  # 重复播放次数和比例
            'song_length': ['mean', 'std'],  # 平均歌曲长度偏好
            'genre_ids': lambda x: x.nunique(),  # 喜欢的流派数量
            'artist_name': lambda x: x.nunique(),  # 喜欢的艺术家数量
        }).reset_index()
        
        # 扁平化列名
        user_stats.columns = ['msno', 'total_songs', 'repeat_plays', 'repeat_ratio', 
                             'avg_song_length', 'std_song_length', 'unique_genres', 'unique_artists']
        
        # 用户活跃度等级
        user_stats['activity_level'] = pd.cut(user_stats['total_songs'], 
                                            bins=[0, 10, 50, 200, np.inf], 
                                            labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # 用户忠诚度（重复播放比例）
        user_stats['loyalty_score'] = user_stats['repeat_ratio'] * 100
        
        # 用户探索性（喜欢不同艺术家和流派的比例）
        user_stats['exploration_score'] = (user_stats['unique_artists'] / user_stats['total_songs'].replace(0, 1)) * 100
        
        # 用户音乐品味稳定性（歌曲长度标准差）
        user_stats['taste_stability'] = 1 / (1 + user_stats['std_song_length'].fillna(0))
        
        print(f"构建了 {len(user_stats)} 个用户的画像特征")
        return user_stats
    
    def build_song_profile_features(self, df):
        """构建歌曲画像特征"""
        print("=== 构建歌曲画像特征 ===")
        
        # 歌曲流行度特征
        song_stats = df.groupby('song_id').agg({
            'msno': 'count',  # 播放次数
            'target': ['sum', 'mean'],  # 重复播放次数和比例
            'song_length': 'first',  # 歌曲长度
            'genre_ids': 'first',  # 流派
            'artist_name': 'first',  # 艺术家
        }).reset_index()
        
        # 扁平化列名
        song_stats.columns = ['song_id', 'play_count', 'repeat_plays', 'repeat_ratio', 
                             'song_length', 'genre_ids', 'artist_name']
        
        # 歌曲流行度等级
        song_stats['popularity_level'] = pd.cut(song_stats['play_count'], 
                                              bins=[0, 10, 50, 200, np.inf], 
                                              labels=['Unpopular', 'Moderate', 'Popular', 'Very_Popular'])
        
        # 歌曲吸引力（重复播放比例）
        song_stats['attraction_score'] = song_stats['repeat_ratio'] * 100
        
        # 歌曲时长分类
        song_stats['duration_category'] = pd.cut(song_stats['song_length'], 
                                                bins=[0, 180, 240, 300, np.inf], 
                                                labels=['Short', 'Medium', 'Long', 'Very_Long'])
        
        print(f"构建了 {len(song_stats)} 首歌曲的画像特征")
        return song_stats
    
    def create_interaction_features(self, df):
        """创建交互特征"""
        print("=== 创建交互特征 ===")
        
        # 用户-歌曲交互特征
        df['user_song_interaction'] = df.groupby(['msno', 'song_id']).cumcount() + 1
        
        # 用户-艺术家交互特征
        df['user_artist_interaction'] = df.groupby(['msno', 'artist_name']).cumcount() + 1
        
        # 用户-流派交互特征
        df['user_genre_interaction'] = df.groupby(['msno', 'genre_ids']).cumcount() + 1
        
        # 时间特征（如果有时间信息）
        if 'registration_init_time' in df.columns:
            df['registration_year'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d').dt.year
            df['registration_month'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d').dt.month
            df['registration_dayofweek'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d').dt.dayofweek
        
        if 'expiration_date' in df.columns:
            df['expiration_year'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d').dt.year
            df['expiration_month'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d').dt.month
        
        # 会员时长特征
        if 'registration_init_time' in df.columns and 'expiration_date' in df.columns:
            df['membership_days'] = (pd.to_datetime(df['expiration_date'], format='%Y%m%d') - 
                                   pd.to_datetime(df['registration_init_time'], format='%Y%m%d')).dt.days
        
        print("交互特征创建完成")
        return df
    
    def create_statistical_features(self, df, group_cols, target_cols):
        """创建统计特征"""
        print(f"=== 创建统计特征 (分组: {group_cols}) ===")
        
        for group_col in group_cols:
            for target_col in target_cols:
                if target_col in df.columns and group_col in df.columns:
                    # 基础统计特征
                    stats = df.groupby(group_col)[target_col].agg([
                        'mean', 'std', 'min', 'max', 'median', 'skew', 'kurt'
                    ]).reset_index()
                    
                    # 重命名列
                    stats.columns = [f"{group_col}_{target_col}_{col}" if col != group_col else group_col 
                                    for col in stats.columns]
                    
                    # 合并到原数据
                    df = df.merge(stats, on=group_col, how='left')
        
        print("统计特征创建完成")
        return df
    
    def create_time_series_features(self, df, time_col='timestamp'):
        """创建时间序列特征"""
        print("=== 创建时间序列特征 ===")
        
        if time_col not in df.columns:
            print(f"警告: 时间列 '{time_col}' 不存在，跳过时间序列特征创建")
            return df
        
        # 确保时间列是datetime类型
        df[time_col] = pd.to_datetime(df[time_col])
        
        # 基础时间特征
        df['year'] = df[time_col].dt.year
        df['month'] = df[time_col].dt.month
        df['day'] = df[time_col].dt.day
        df['dayofweek'] = df[time_col].dt.dayofweek
        df['hour'] = df[time_col].dt.hour
        df['weekofyear'] = df[time_col].dt.isocalendar().week
        df['quarter'] = df[time_col].dt.quarter
        
        # 周末标识
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        
        # 时间段标识
        df['time_period'] = pd.cut(df['hour'], 
                                  bins=[0, 6, 12, 18, 24], 
                                  labels=['Night', 'Morning', 'Afternoon', 'Evening'])
        
        print("时间序列特征创建完成")
        return df
    
    def create_text_features(self, df, text_cols):
        """创建文本特征"""
        print(f"=== 创建文本特征 (列: {text_cols}) ===")
        
        for col in text_cols:
            if col in df.columns:
                # 文本长度特征
                df[f'{col}_length'] = df[col].astype(str).str.len()
                df[f'{col}_word_count'] = df[col].astype(str).str.split().str.len()
                
                # TF-IDF特征（如果文本内容丰富）
                if df[col].dtype == 'object' and df[col].nunique() > 10:
                    try:
                        tfidf = TfidfVectorizer(max_features=100, stop_words='english')
                        tfidf_matrix = tfidf.fit_transform(df[col].astype(str).fillna(''))
                        
                        # 将TF-IDF特征转换为DataFrame
                        tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), 
                                               columns=[f'{col}_tfidf_{i}' for i in range(tfidf_matrix.shape[1])])
                        
                        # 合并到原数据
                        df = pd.concat([df.reset_index(drop=True), tfidf_df], axis=1)
                        
                        self.encoders[f'{col}_tfidf'] = tfidf
                        print(f"  为 {col} 创建了 {tfidf_matrix.shape[1]} 个TF-IDF特征")
                    except:
                        print(f"  跳过 {col} 的TF-IDF特征创建")
        
        print("文本特征创建完成")
        return df
    
    def apply_dimensionality_reduction(self, df, feature_cols, method='pca', n_components=50):
        """应用降维技术"""
        print(f"=== 应用降维 ({method}, {n_components} components) ===")
        
        # 选择数值特征
        numeric_features = df[feature_cols].select_dtypes(include=[np.number])
        
        if numeric_features.shape[1] <= n_components:
            print(f"特征数量 ({numeric_features.shape[1]}) 已经小于等于目标维度 ({n_components})")
            return df
        
        # 标准化
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(numeric_features.fillna(0))
        self.scalers[f'{method}_scaler'] = scaler
        
        # 应用降维
        if method == 'pca':
            reducer = PCA(n_components=n_components, random_state=42)
        elif method == 'svd':
            reducer = TruncatedSVD(n_components=n_components, random_state=42)
        else:
            raise ValueError(f"不支持的降维方法: {method}")
        
        reduced_features = reducer.fit_transform(scaled_features)
        self.pca_models[method] = reducer
        
        # 创建降维特征DataFrame
        reduced_df = pd.DataFrame(reduced_features, 
                                 columns=[f'{method}_{i}' for i in range(n_components)])
        
        # 合并到原数据
        df = pd.concat([df.reset_index(drop=True), reduced_df], axis=1)
        
        print(f"降维完成: {numeric_features.shape[1]} -> {n_components}")
        print(f"解释方差比: {reducer.explained_variance_ratio_.sum():.4f}")
        
        return df
    
    def create_clustering_features(self, df, feature_cols, n_clusters=5):
        """创建聚类特征"""
        print(f"=== 创建聚类特征 (n_clusters={n_clusters}) ===")
")
        
        # 选择数值特征
        numeric_features = df[feature_cols].select_dtypes(include=[np.number]).fillna(0)
        
        # 标准化
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(numeric_features)
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_features)
        
        # 添加聚类标签
        df['cluster_label'] = cluster_labels
        
        # 添加聚类距离特征
        distances = kmeans.transform(scaled_features)
        for i in range(n_clusters):
            df[f'distance_to_cluster_{i}'] = distances[:, i]
        
        # 保存模型
        self.clustering_models['kmeans'] = kmeans
        self.scalers['clustering'] = scaler
        
        print(f"聚类特征创建完成，共 {n_clusters} 个簇")
        print("簇分布:")
        print(pd.Series(cluster_labels).value_counts().sort_index())
        
        return df
    
    def create_cross_features(self, df, feature_pairs):
        """创建交叉特征"""
        print("=== 创建交叉特征 ===")
        
        for feat1, feat2 in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                # 数值特征的交叉
                if df[feat1].dtype in ['int64', 'float64'] and df[feat2].dtype in ['int64', 'float64']:
                    # 乘积
                    df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
                    # 比值（避免除零）
                    df[f'{feat1}_div_{feat2}'] = df[feat1] / (df[feat2] + 1e-8)
                    # 差值
                    df[f'{feat1}_sub_{feat2}'] = df[feat1] - df[feat2]
                
                # 类别特征的交叉
                elif df[feat1].dtype == 'object' and df[feat2].dtype == 'object':
                    df[f'{feat1}_{feat2}'] = df[feat1].astype(str) + '_' + df[feat2].astype(str)
        
        print("交叉特征创建完成")
        return df
    
    def feature_selection_by_importance(self, df, target_col, method='correlation', top_k=50):
        """基于重要性的特征选择"""
        print(f"=== 特征选择 (method={method}, top_k={top_k}) ===")
        
        # 选择数值特征
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        if method == 'correlation':
            # 计算相关性
            correlations = df[numeric_cols].corrwith(df[target_col]).abs()
            correlations = correlations.sort_values(ascending=False)
            
            selected_features = correlations.head(top_k).index.tolist()
            self.feature_importance['correlation'] = correlations
            
            print(f"基于相关性选择了 {len(selected_features)} 个特征")
            print("Top 10 特征相关性:")
            print(correlations.head(10))
            
        elif method == 'variance':
            # 计算方差
            variances = df[numeric_cols].var()
            variances = variances.sort_values(ascending=False)
            
            selected_features = variances.head(top_k).index.tolist()
            self.feature_importance['variance'] = variances
            
            print(f"基于方差选择了 {len(selected_features)} 个特征")
            
        else:
            raise ValueError(f"不支持的特征选择方法: {method}")
        
        return selected_features
    
    def scale_features(self, df, feature_cols, method='standard'):
        """特征缩放"""
        print(f"=== 特征缩放 (method={method}) ===")
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"不支持的缩放方法: {method}")
        
        # 应用缩放
        df[feature_cols] = scaler.fit_transform(df[feature_cols].fillna(0))
        self.scalers[method] = scaler
        
        print(f"使用 {method} 方法缩放了 {len(feature_cols)} 个特征")
        
        return df
    
    def generate_feature_report(self, df, target_col='target'):
        """生成特征工程报告"""
        print("\n=== 特征工程报告 ===")
        
        # 基础信息
        print(f"数据集形状: {df.shape}")
        print(f"目标列: {target_col}")
        
        # 特征类型统计
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"数值特征数量: {len(numeric_features)}")
        print(f"类别特征数量: {len(categorical_features)}")
        
        # 缺失值统计
        missing_stats = df.isnull().sum()
        missing_features = missing_stats[missing_stats > 0]
        
        if len(missing_features) > 0:
            print(f"\n缺失值特征数量: {len(missing_features)}")
            print("Top 10 缺失值特征:")
            print(missing_features.head(10))
        
        # 特征重要性（如果有目标列）
        if target_col in df.columns:
            correlations = df[numeric_features].corrwith(df[target_col]).abs()
            print(f"\n特征相关性统计:")
            print(f"平均相关性: {correlations.mean():.4f}")
            print(f"最大相关性: {correlations.max():.4f}")
            print(f"最小相关性: {correlations.min():.4f}")
            
            print("\nTop 10 最相关特征:")
            print(correlations.sort_values(ascending=False).head(10))
        
        return {
            'shape': df.shape,
            'numeric_features': len(numeric_features),
            'categorical_features': len(categorical_features),
            'missing_features': len(missing_features),
            'correlation_stats': correlations.describe() if target_col in df.columns else None
        }

if __name__ == "__main__":
    # 测试高级特征工程
    from data_preprocessing import create_sample_data
    
    # 创建示例数据
    sample_data = create_sample_data(n_samples=10000)
    
    # 初始化特征工程器
    engineer = AdvancedFeatureEngineer()
    
    # 构建用户画像特征
    user_profiles = engineer.build_user_profile_features(sample_data)
    
    # 构建歌曲画像特征
    song_profiles = engineer.build_song_profile_features(sample_data)
    
    # 创建交互特征
    data_with_interactions = engineer.create_interaction_features(sample_data.copy())
    
    # 创建统计特征
    data_with_stats = engineer.create_statistical_features(
        data_with_interactions, 
        group_cols=['msno', 'song_id'], 
        target_cols=['song_length']
    )
    
    # 生成特征报告
    report = engineer.generate_feature_report(data_with_stats)
    
    print("\n高级特征工程测试完成！")