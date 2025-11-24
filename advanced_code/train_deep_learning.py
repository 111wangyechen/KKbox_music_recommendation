"""
深度学习模型训练启动脚本
支持GPU加速训练，包含DCNv2、DIN、Wide & Deep三种模型
"""

import pandas as pd
import numpy as np
from advanced_deep_learning_models import DeepLearningRecommender
import torch
import warnings
warnings.filterwarnings('ignore')

def check_gpu_availability():
    """检查GPU可用性并配置设备"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   🎮 检测到GPU可用！")
        print(f"   📱 GPU数量: {gpu_count}")
        print(f"   🎯 GPU名称: {gpu_name}")
        print(f"   💾 GPU总内存: {gpu_memory:.1f} GB")
        return device, gpu_memory
    else:
        print("   ⚠️  未检测到GPU，将使用CPU训练")
        return torch.device('cpu'), 0

def get_gpu_memory_usage():
    """获取当前GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        return allocated, cached
    return 0, 0

def main():
    """
    主训练函数
    """
    print("🎵 KKBOX深度学习推荐系统GPU训练开始 🎵")
    print("=" * 60)
    
    # 检查GPU可用性
    device, gpu_memory = check_gpu_availability()
    print("=" * 60)
    
    # 1. 数据准备
    print("📊 步骤1: 加载训练数据...")
    data_path = "../datasets/processed_train_data.csv"
    
    try:
        # 读取数据（如果数据很大，可以先读取一部分进行测试）
        print("   正在加载数据文件...")
        df = pd.read_csv(data_path)
        print(f"   ✅ 数据加载成功！数据形状: {df.shape}")
        
        # 显示数据基本信息
        print(f"   📋 数据列名: {list(df.columns)[:10]}...")  # 只显示前10列
        print(f"   📈 目标变量分布:")
        if 'target' in df.columns:
            print(df['target'].value_counts())
        else:
            print("   ⚠️  未找到'target'列，请检查数据")
            return
            
    except Exception as e:
        print(f"   ❌ 数据加载失败: {e}")
        print("   💡 请确保数据文件路径正确")
        return
    
    # 2. 数据预处理
    print("\n🔧 步骤2: 数据预处理...")
    
    # 选择特征列（排除目标变量）
    feature_cols = [col for col in df.columns if col != 'target']
    
    # 处理缺失值
    df = df.fillna(0)
    
    # 如果数据量太大，进行采样
    if len(df) > 100000:
        print(f"   📉 数据量较大({len(df)}行)，进行采样...")
        df_sample = df.sample(n=100000, random_state=42)
        print(f"   ✅ 采样完成，新数据形状: {df_sample.shape}")
    else:
        df_sample = df
    
    # 分离特征和目标
    X = df_sample[feature_cols]
    y = df_sample['target']
    
    print(f"   ✅ 数据预处理完成")
    print(f"   📊 特征数量: {len(feature_cols)}")
    print(f"   📊 样本数量: {len(X)}")
    
    # 3. 选择模型
    print("\n🤖 步骤3: 选择深度学习模型...")
    print("   可用模型:")
    print("   1. DCNv2 - Deep & Cross Network V2 (推荐)")
    print("   2. DIN - Deep Interest Network")
    print("   3. WideAndDeep - Wide & Deep Learning")
    
    # 默认选择DCNv2
    model_type = "DCNv2"
    print(f"   🎯 选择模型: {model_type}")
    
    # 4. 创建和训练模型
    print(f"\n🏋️ 步骤4: 开始训练{model_type}模型...")
    
    try:
        # 创建推荐器（指定设备）
        recommender = DeepLearningRecommender(model_type=model_type, device=device)
        
        # 准备数据
        print("   📋 准备训练数据...")
        
        # 合并特征和目标变量进行预处理
        df_processed = pd.concat([X, y], axis=1)
        
        # 由于数据都是数值型，我们需要手动指定一些特征作为分类特征
        # 这样可以让模型正确处理数据
        categorical_cols = ['source_system_tab', 'source_screen_name', 'source_type']
        continuous_cols = ['user_activity_count', 'song_popularity_count', 'user_song_interaction']
        
        df_processed = recommender.prepare_data(
            df_processed, 
            target_col='target',
            categorical_cols=categorical_cols,
            continuous_cols=continuous_cols
        )
        
        # 分离处理后的特征和目标
        X_processed = df_processed.drop('target', axis=1)
        y_processed = df_processed['target']
        
        # 分割训练验证集
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y_processed, test_size=0.2, random_state=42, stratify=y_processed
        )
        
        # 创建模型
        print("   🏗️ 创建模型架构...")
        model = recommender.create_model()
        print(f"   ✅ 模型创建成功！")
        print(f"   📱 训练设备: {recommender.device}")
        
        # 根据设备调整训练参数
        if device.type == 'cuda':
            batch_size = 2048  # GPU可以使用更大的batch size
            learning_rate = 0.002  # GPU可以使用稍高的学习率
            epochs = 100  # GPU训练更快，可以训练更多epoch
            print(f"   🚀 GPU训练模式: batch_size={batch_size}, learning_rate={learning_rate}, epochs={epochs}")
        else:
            batch_size = 512   # CPU使用较小的batch size
            learning_rate = 0.001
            epochs = 50
            print(f"   🐌 CPU训练模式: batch_size={batch_size}, learning_rate={learning_rate}, epochs={epochs}")
        
        # 训练模型
        print("   🚀 开始模型训练...")
        print(f"   ⏱️ 训练参数: epochs={epochs}, batch_size={batch_size}, learning_rate={learning_rate}")
        
        # 添加训练进度监控
        if device.type == 'cuda':
            print(f"   📊 GPU内存监控已启用")
        
        history = recommender.train_model(
            X_train, y_train, 
            X_val, y_val,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate
        )
        
        # 训练完成后显示GPU内存使用情况
        if device.type == 'cuda':
            allocated, cached = get_gpu_memory_usage()
            print(f"   📊 训练完成GPU内存使用: {allocated:.2f}GB 已分配, {cached:.2f}GB 已缓存")
            # 清理GPU缓存
            torch.cuda.empty_cache()
            print("   🧹 GPU缓存已清理")
        
        print("   ✅ 模型训练完成！")
        
        # 5. 模型评估
        print("\n📊 步骤5: 模型性能评估...")
        
        # 在验证集上评估
        val_metrics = recommender.evaluate(X_val, y_val)
        
        print("   📈 验证集性能指标:")
        for metric, value in val_metrics.items():
            print(f"      {metric.upper()}: {value:.4f}")
        
        # 6. 保存模型
        print("\n💾 步骤6: 保存训练好的模型...")
        
        # 创建模型保存目录
        import os
        model_dir = "../results/models"
        os.makedirs(model_dir, exist_ok=True)
        
        # 根据设备类型选择不同的保存路径
        if device.type == 'cuda':
            model_save_path = f"{model_dir}/{model_type.lower()}_gpu_model.pth"
            # 保存GPU模型配置信息
            config_info = {
                'model_type': model_type,
                'device': str(device),
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'epochs': epochs,
                'gpu_name': torch.cuda.get_device_name(0),
                'feature_dims': recommender.feature_dims
            }
            config_path = f"{model_dir}/{model_type.lower()}_gpu_config.pkl"
            import pickle
            with open(config_path, 'wb') as f:
                pickle.dump(config_info, f)
            print(f"   📋 模型配置已保存到: {config_path}")
        else:
            model_save_path = f"{model_dir}/{model_type.lower()}_cpu_model.pth"
        
        # 保存模型状态字典
        torch.save(recommender.model.state_dict(), model_save_path)
        print(f"   ✅ 模型已保存到: {model_save_path}")
        
        # 保存训练历史
        history_path = f"{model_dir}/{model_type.lower()}_training_history.pkl"
        with open(history_path, 'wb') as f:
            pickle.dump(history, f)
        print(f"   📈 训练历史已保存到: {history_path}")
        
        # 7. 训练总结
        print("\n🎉 训练完成总结")
        print("=" * 60)
        print(f"✅ 模型类型: {model_type}")
        print(f"✅ 训练设备: {device}")
        print(f"✅ 训练样本数: {len(X_train)}")
        print(f"✅ 验证样本数: {len(X_val)}")
        print(f"✅ 训练轮数: {epochs}")
        print(f"✅ 批次大小: {batch_size}")
        print(f"✅ 学习率: {learning_rate}")
        print(f"✅ 最佳AUC: {max(history['val_auc']):.4f}")
        print(f"✅ 最终AUC: {val_metrics['auc']:.4f}")
        print(f"✅ 准确率: {val_metrics['accuracy']:.4f}")
        print(f"✅ F1分数: {val_metrics['f1']:.4f}")
        
        if device.type == 'cuda':
            print(f"✅ GPU加速训练完成")
            print(f"✅ 模型保存: {model_save_path}")
            print(f"✅ 配置保存: {config_path}")
        else:
            print(f"✅ CPU训练完成")
            print(f"✅ 模型保存: {model_save_path}")
        
        print(f"\n🎊 恭喜！{model_type}模型训练成功完成！")
        if device.type == 'cuda':
            print("🚀 GPU训练显著提升了训练速度！")
        print("💡 您可以使用训练好的模型进行预测了。")
        
    except Exception as e:
        print(f"   ❌ 训练过程中出现错误: {e}")
        print("   💡 请检查数据格式和依赖包是否正确安装")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()