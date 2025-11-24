import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import os

# 设置随机种子
np.random.seed(42)

def load_and_explore_data(train_path=None, test_path=None):
    """
    加载并探索数据
    """
    print("=== 数据探索和预处理 ===")
    
    # 如果没有提供路径，创建示例数据用于演示
    if train_path is None or not os.path.exists(train_path):
        print("未找到训练数据，创建示例数据进行演示...")
        # 创建示例训练数据
        train_data = create_sample_data()
    else:
        train_data = pd.read_csv(train_path)
    
    # 基本信息
    print("\n数据集形状:", train_data.shape)
    print("\n前5行数据:")
    print(train_data.head())
    
    # 数据类型和缺失值检查
    print("\n数据类型:")
    print(train_data.dtypes)
    
    print("\n缺失值统计:")
    print(train_data.isnull().sum())
    
    # 目标变量分布
    print("\n目标变量分布:")
    print(train_data['target'].value_counts())
    print("正样本比例:", train_data['target'].mean())
    
    # 可视化目标变量分布
    plt.figure(figsize=(8, 6))
    sns.countplot(x='target', data=train_data)
    plt.title('Target Variable Distribution')
    plt.savefig('target_distribution.png')
    plt.close()
    
    # 特征分布分析
    print("\n特征分布分析:")
    for col in train_data.columns:
        if col != 'target' and train_data[col].nunique() < 100:  # 只分析类别数较少的特征
            print(f"\n{col}的唯一值数量: {train_data[col].nunique()}")
            print(train_data[col].value_counts().head())
    
    return train_data

def preprocess_data(data):
    """
    预处理数据
    """
    print("\n=== 数据预处理 ===")
    
    # 复制数据以避免修改原始数据
    df = data.copy()
    
    # 处理缺失值
    print("\n处理缺失值...")
    # 对于类别特征，用众数填充
    categorical_cols = ['source_system_tab', 'source_screen_name', 'source_type']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    # 标签编码
    print("\n对类别特征进行编码...")
    le_dict = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dict[col] = le
    
    # 用户和歌曲ID编码
    print("\n对用户ID和歌曲ID进行编码...")
    for id_col in ['msno', 'song_id']:
        if id_col in df.columns:
            le = LabelEncoder()
            df[id_col] = le.fit_transform(df[id_col])
            le_dict[id_col] = le
    
    # 创建特征组合（示例）
    print("\n创建特征组合...")
    if 'msno' in df.columns and 'song_id' in df.columns:
        df['user_song_interaction'] = df['msno'].astype(str) + '_' + df['song_id'].astype(str)
        le_interaction = LabelEncoder()
        df['user_song_interaction'] = le_interaction.fit_transform(df['user_song_interaction'])
    
    print("\n预处理后的数据集形状:", df.shape)
    print("预处理后的特征:", df.columns.tolist())
    
    return df, le_dict

def create_sample_data(n_samples=10000):
    """
    创建示例数据用于演示
    """
    # 创建用户ID
    users = [f'user_{i}' for i in range(n_samples // 5)]
    # 创建歌曲ID
    songs = [f'song_{i}' for i in range(n_samples // 2)]
    # 创建系统标签
    source_tabs = ['explore', 'my library', 'search', 'radio', 'listen with']
    # 创建屏幕名称
    screen_names = ['Local playlist more', 'My library', 'Online playlist more', 'Album more', 'Search']
    # 创建来源类型
    source_types = ['local-library', 'online-playlist', 'album', 'song', 'radio']
    
    # 生成数据
    data = {
        'msno': np.random.choice(users, n_samples),
        'song_id': np.random.choice(songs, n_samples),
        'source_system_tab': np.random.choice(source_tabs, n_samples),
        'source_screen_name': np.random.choice(screen_names, n_samples),
        'source_type': np.random.choice(source_types, n_samples),
        'target': np.random.binomial(1, 0.3, n_samples)  # 30%的正样本比例
    }
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # 加载和预处理数据
    train_data = load_and_explore_data()
    processed_data, label_encoders = preprocess_data(train_data)
    
    # 保存预处理后的数据
    processed_data.to_csv('../datasets/processed_train_data.csv', index=False)
    print("\n预处理后的数据已保存为 ../datasets/processed_train_data.csv")