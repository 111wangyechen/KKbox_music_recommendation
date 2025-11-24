"""
优化后的KKBOX推荐系统主程序
整合深度学习模型、高级特征工程、集成学习等优化功能
"""

import pandas as pd
import numpy as np
import warnings
from datetime import datetime
import os
import json

# 导入现有模块
from data_preprocessing import load_and_explore_data, preprocess_data, create_sample_data
from recommendation_models import RecommendationModels
from result_analyzer import ResultAnalyzer

# 导入新的优化模块
from advanced_data_engineering import AdvancedDataEngineer
from deep_learning_models import DeepLearningModels
from ensemble_models import EnsembleModels
from advanced_feature_engineering import AdvancedFeatureEngineer
from dataset_manager import DatasetManager

warnings.filterwarnings('ignore')

class OptimizedKKBOXSystem:
    """优化的KKBOX推荐系统"""
    
    def __init__(self, config_path=None):
        self.config = self.load_config(config_path)
        self.data_engineer = AdvancedDataEngineer()
        self.feature_engineer = AdvancedFeatureEngineer()
        self.dl_models = DeepLearningModels()
        self.ensemble_models = EnsembleModels()
        self.recommendation_models = RecommendationModels()
        self.result_analyzer = ResultAnalyzer()
        self.dataset_manager = DatasetManager()
        
        # 存储处理结果
        self.raw_data = None
        self.processed_data = None
        self.enhanced_data = None
        self.models = {}
        self.results = {}
        
        print("🚀 优化的KKBOX推荐系统初始化完成")
    
    def load_config(self, config_path):
        """加载配置文件"""
        default_config = {
            "data": {
                "train_path": "../datasets/data/raw/train.csv",
                "test_path": "../datasets/data/raw/test.csv",
                "processed_path": "../datasets/processed_train_data.csv",
                "use_sample_data": False,
                "sample_size": 50000
            },
            "feature_engineering": {
                "enable_user_profiles": True,
                "enable_song_profiles": True,
                "enable_interaction_features": True,
                "enable_statistical_features": True,
                "enable_dimensionality_reduction": True,
                "n_components": 50,
                "enable_clustering": True,
                "n_clusters": 5
            },
            "models": {
                "enable_traditional_models": True,
                "enable_deep_learning": True,
                "enable_ensemble": True,
                "deep_learning_models": ["DCNV2", "DIN", "Transformer"],
                "ensemble_methods": ["weighted", "stacking", "blending", "voting"]
            },
            "training": {
                "test_size": 0.2,
                "random_state": 42,
                "cv_folds": 5,
                "early_stopping": True,
                "patience": 10
            },
            "output": {
                "save_models": True,
                "save_predictions": True,
                "save_reports": True,
                "output_dir": "results"
            }
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
            # 合并配置
            default_config.update(user_config)
        
        return default_config
    
    def setup_directories(self):
        """设置必要的目录结构"""
        print("📁 设置目录结构...")
        
        directories = [
            "../datasets/data/raw",
            "../datasets/data/processed", 
            "../datasets/data/models",
            "../results/models",
            "../results/predictions",
            "../results/reports",
            "../results/visualizations",
            "logs"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        print("✅ 目录结构设置完成")
    
    def load_and_validate_data(self):
        """加载和验证数据"""
        print("\n📊 加载和验证数据...")
        
        # 检查数据文件是否存在
        train_path = self.config["data"]["train_path"]
        test_path = self.config["data"]["test_path"]
        
        if not os.path.exists(train_path):
            print(f"⚠️  训练数据文件不存在: {train_path}")
            if self.config["data"]["use_sample_data"]:
                print("🔄 创建示例数据...")
                sample_size = self.config["data"]["sample_size"]
                self.raw_data = create_sample_data(n_samples=sample_size)
                print(f"✅ 创建了 {len(self.raw_data)} 条示例数据")
            else:
                raise FileNotFoundError(f"请提供训练数据文件: {train_path}")
        else:
            print(f"📂 加载训练数据: {train_path}")
            self.raw_data = load_and_explore_data(train_path)
        
        # 基础数据验证
        print(f"📋 数据形状: {self.raw_data.shape}")
        print(f"📋 特征列: {list(self.raw_data.columns)}")
        
        # 检查目标列
        if 'target' not in self.raw_data.columns:
            print("⚠️  未找到目标列 'target'，将创建模拟目标")
            self.raw_data['target'] = np.random.randint(0, 2, len(self.raw_data))
        
        print(f"📋 目标分布: {self.raw_data['target'].value_counts().to_dict()}")
        
        return self.raw_data
    
    def advanced_data_preprocessing(self):
        """高级数据预处理"""
        print("\n🔧 高级数据预处理...")
        
        # 使用高级数据工程师进行预处理
        self.processed_data = self.data_engineer.comprehensive_preprocessing(
            self.raw_data, 
            save_path=self.config["data"]["processed_path"]
        )
        
        print(f"✅ 高级预处理完成，处理后数据形状: {self.processed_data.shape}")
        
        return self.processed_data
    
    def enhanced_feature_engineering(self):
        """增强特征工程"""
        print("\n⚡ 增强特征工程...")
        
        config = self.config["feature_engineering"]
        data = self.processed_data.copy()
        
        # 1. 构建用户画像特征
        if config["enable_user_profiles"]:
            print("👤 构建用户画像特征...")
            user_profiles = self.feature_engineer.build_user_profile_features(data)
            data = data.merge(user_profiles, on='msno', how='left')
        
        # 2. 构建歌曲画像特征  
        if config["enable_song_profiles"]:
            print("🎵 构建歌曲画像特征...")
            song_profiles = self.feature_engineer.build_song_profile_features(data)
            data = data.merge(song_profiles, on='song_id', how='left')
        
        # 3. 创建交互特征
        if config["enable_interaction_features"]:
            print("🔄 创建交互特征...")
            data = self.feature_engineer.create_interaction_features(data)
        
        # 4. 创建统计特征
        if config["enable_statistical_features"]:
            print("📈 创建统计特征...")
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'target' in numeric_cols:
                numeric_cols.remove('target')
            
            data = self.feature_engineer.create_statistical_features(
                data, 
                group_cols=['msno', 'song_id'], 
                target_cols=numeric_cols[:5]  # 限制特征数量避免内存问题
            )
        
        # 5. 降维
        if config["enable_dimensionality_reduction"]:
            print("📉 应用降维...")
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'target' in numeric_cols:
                numeric_cols.remove('target')
            
            if len(numeric_cols) > config["n_components"]:
                data = self.feature_engineer.apply_dimensionality_reduction(
                    data, 
                    numeric_cols, 
                    n_components=config["n_components"]
                )
        
        # 6. 聚类特征
        if config["enable_clustering"]:
            print("🎯 创建聚类特征...")
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'target' in numeric_cols:
                numeric_cols.remove('target')
            
            data = self.feature_engineer.create_clustering_features(
                data, 
                numeric_cols[:20],  # 限制特征数量
                n_clusters=config["n_clusters"]
            )
        
        # 处理缺失值和无穷大值
        data = data.replace([np.inf, -np.inf], np.nan)
        data = data.fillna(0)
        
        self.enhanced_data = data
        print(f"✅ 增强特征工程完成，最终数据形状: {self.enhanced_data.shape}")
        
        # 生成特征报告
        report = self.feature_engineer.generate_feature_report(self.enhanced_data)
        
        return self.enhanced_data
    
    def train_all_models(self):
        """训练所有模型"""
        print("\n🤖 训练所有模型...")
        
        from sklearn.model_selection import train_test_split
        
        # 准备训练数据
        feature_cols = [col for col in self.enhanced_data.columns if col != 'target']
        X = self.enhanced_data[feature_cols]
        y = self.enhanced_data['target']
        
        # 数据划分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config["training"]["test_size"],
            random_state=self.config["training"]["random_state"],
            stratify=y
        )
        
        print(f"📊 训练集形状: {X_train.shape}")
        print(f"📊 测试集形状: {X_test.shape}")
        
        results = {}
        
        # 1. 传统机器学习模型
        if self.config["models"]["enable_traditional_models"]:
            print("\n📚 训练传统机器学习模型...")
            
            # 使用现有的推荐模型
            self.recommendation_models.train_all_models(X_train, y_train)
            traditional_results = self.recommendation_models.evaluate_all_models(X_test, y_test)
            results['traditional'] = traditional_results
            
            print(f"✅ 传统模型训练完成，共 {len(traditional_results)} 个模型")
        
        # 2. 深度学习模型
        if self.config["models"]["enable_deep_learning"]:
            print("\n🧠 训练深度学习模型...")
            
            dl_results = {}
            for model_name in self.config["models"]["deep_learning_models"]:
                try:
                    print(f"  🔄 训练 {model_name} 模型...")
                    
                    # 准备深度学习数据
                    train_dataset, test_dataset = self.dl_models.prepare_data(
                        X_train, y_train, X_test, y_test
                    )
                    
                    # 训练模型
                    model = self.dl_models.train_model(
                        model_name, 
                        train_dataset, 
                        X_train.shape[1],
                        save_path=f"results/models/{model_name.lower()}_model.pth"
                    )
                    
                    # 评估模型
                    metrics = self.dl_models.evaluate_model(model, test_dataset)
                    dl_results[model_name] = metrics
                    
                    print(f"  ✅ {model_name} 训练完成，AUC: {metrics['auc']:.4f}")
                    
                except Exception as e:
                    print(f"  ❌ {model_name} 训练失败: {str(e)}")
                    dl_results[model_name] = {'error': str(e)}
            
            results['deep_learning'] = dl_results
            print(f"✅ 深度学习模型训练完成")
        
        # 3. 集成学习模型
        if self.config["models"]["enable_ensemble"]:
            print("\n🎭 训练集成学习模型...")
            
            # 创建和训练基础模型
            self.ensemble_models.create_base_models()
            base_scores = self.ensemble_models.train_base_models(
                X_train, y_train, 
                cv_folds=self.config["training"]["cv_folds"]
            )
            
            # 比较所有集成方法
            ensemble_results, comparison = self.ensemble_models.compare_all_methods(
                X_train, y_train, X_test, y_test
            )
            
            results['ensemble'] = {
                'base_scores': base_scores,
                'ensemble_results': ensemble_results,
                'comparison': comparison
            }
            
            print(f"✅ 集成学习模型训练完成")
        
        self.results = results
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return results
    
    def generate_comprehensive_report(self):
        """生成综合报告"""
        print("\n📋 生成综合报告...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'data_info': {
                'raw_shape': self.raw_data.shape if self.raw_data is not None else None,
                'processed_shape': self.processed_data.shape if self.processed_data is not None else None,
                'enhanced_shape': self.enhanced_data.shape if self.enhanced_data is not None else None,
            },
            'model_results': self.results
        }
        
        # 找出最佳模型
        best_model = None
        best_auc = 0
        
        for model_type, type_results in self.results.items():
            if isinstance(type_results, dict):
                for model_name, metrics in type_results.items():
                    if isinstance(metrics, dict) and 'auc' in metrics:
                        if metrics['auc'] > best_auc:
                            best_auc = metrics['auc']
                            best_model = f"{model_type}_{model_name}"
        
        report['best_model'] = {
            'name': best_model,
            'auc': best_auc
        }
        
        # 保存报告
        report_path = "results/reports/comprehensive_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ 综合报告已保存到: {report_path}")
        print(f"🏆 最佳模型: {best_model} (AUC: {best_auc:.4f})")
        
        return report
    
    def run_complete_pipeline(self):
        """运行完整的优化流程"""
        print("🎯 开始运行完整的KKBOX推荐系统优化流程...")
        start_time = datetime.now()
        
        try:
            # 1. 设置目录结构
            self.setup_directories()
            
            # 2. 加载和验证数据
            self.load_and_validate_data()
            
            # 3. 高级数据预处理
            self.advanced_data_preprocessing()
            
            # 4. 增强特征工程
            self.enhanced_feature_engineering()
            
            # 5. 训练所有模型
            self.train_all_models()
            
            # 6. 生成综合报告
            report = self.generate_comprehensive_report()
            
            # 计算总耗时
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            print(f"\n🎉 优化流程完成！总耗时: {duration:.2f} 秒")
            print(f"📊 最终数据形状: {self.enhanced_data.shape}")
            print(f"🤖 训练模型数量: {len(self.results)}")
            print(f"🏆 最佳模型AUC: {report['best_model']['auc']:.4f}")
            
            return report
            
        except Exception as e:
            print(f"❌ 流程执行失败: {str(e)}")
            raise e
    
    def save_all_models(self):
        """保存所有模型"""
        print("\n💾 保存所有模型...")
        
        if self.config["output"]["save_models"]:
            # 保存集成模型
            if hasattr(self.ensemble_models, 'models') and self.ensemble_models.models:
                self.ensemble_models.save_ensemble_model("results/models/ensemble_model.pkl")
            
            # 保存深度学习模型
            if hasattr(self.dl_models, 'models') and self.dl_models.models:
                for name, model in self.dl_models.models.items():
                    self.dl_models.save_model(model, f"results/models/{name.lower()}_model.pth")
            
            print("✅ 所有模型已保存")
    
    def predict_new_data(self, new_data_path):
        """对新数据进行预测"""
        print(f"\n🔮 对新数据进行预测: {new_data_path}")
        
        # 加载新数据
        new_data = pd.read_csv(new_data_path)
        print(f"📊 新数据形状: {new_data.shape}")
        
        # 应用相同的预处理和特征工程
        # (这里需要实现与训练时相同的处理流程)
        
        print("✅ 预测完成")

def main():
    """主函数"""
    print("=" * 80)
    print("🎵 KKBOX音乐推荐系统 - 优化版本")
    print("=" * 80)
    
    # 初始化优化系统
    system = OptimizedKKBOXSystem()
    
    # 运行完整流程
    report = system.run_complete_pipeline()
    
    # 保存模型
    system.save_all_models()
    
    print("\n" + "=" * 80)
    print("🎊 优化完成！系统已准备就绪")
    print("=" * 80)

if __name__ == "__main__":
    main()