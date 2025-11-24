"""
测试优化后的KKBOX推荐系统
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_individual_modules():
    """测试各个模块"""
    print("🧪 测试各个模块...")
    
    try:
        # 测试数据预处理模块
        print("\n1. 测试数据预处理模块...")
        from data_preprocessing import create_sample_data
        sample_data = create_sample_data(n_samples=1000)
        print(f"✅ 数据预处理模块正常，生成数据形状: {sample_data.shape}")
        
        # 测试高级数据工程模块
        print("\n2. 测试高级数据工程模块...")
        from advanced_data_engineering import AdvancedDataEngineer
        engineer = AdvancedDataEngineer()
        processed_data = engineer.comprehensive_preprocessing(sample_data)
        print(f"✅ 高级数据工程模块正常，处理后数据形状: {processed_data.shape}")
        
        # 测试高级特征工程模块
        print("\n3. 测试高级特征工程模块...")
        from advanced_feature_engineering import AdvancedFeatureEngineer
        feature_engineer = AdvancedFeatureEngineer()
        enhanced_data = feature_engineer.build_user_profile_features(processed_data)
        print(f"✅ 高级特征工程模块正常，用户画像数据形状: {enhanced_data.shape}")
        
        # 测试深度学习模块
        print("\n4. 测试深度学习模块...")
        try:
            from deep_learning_models import DeepLearningModels
            dl_models = DeepLearningModels()
            print("✅ 深度学习模块导入成功")
        except ImportError as e:
            print(f"⚠️  深度学习模块导入失败（可能缺少torch）: {e}")
        
        # 测试集成学习模块
        print("\n5. 测试集成学习模块...")
        from ensemble_models import EnsembleModels
        ensemble = EnsembleModels()
        models = ensemble.create_base_models()
        print(f"✅ 集成学习模块正常，创建 {len(models)} 个基础模型")
        
        print("\n🎉 所有模块测试通过！")
        return True
        
    except Exception as e:
        print(f"❌ 模块测试失败: {str(e)}")
        return False

def test_optimized_system():
    """测试优化后的完整系统"""
    print("\n🚀 测试优化后的完整系统...")
    
    try:
        from optimized_main import OptimizedKKBOXSystem
        
        # 创建系统实例
        system = OptimizedKKBOXSystem()
        
        # 运行简化流程（减少数据量以提高测试速度）
        system.config["data"]["sample_size"] = 2000
        system.config["feature_engineering"]["n_components"] = 10
        system.config["training"]["cv_folds"] = 2
        
        # 运行流程
        report = system.run_complete_pipeline()
        
        print(f"✅ 完整系统测试成功！")
        print(f"📊 最佳模型AUC: {report['best_model']['auc']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 完整系统测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def check_dependencies():
    """检查依赖包"""
    print("📦 检查依赖包...")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'lightgbm'
    ]
    
    optional_packages = [
        'torch', 'xgboost', 'matplotlib', 'seaborn'
    ]
    
    missing_required = []
    missing_optional = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} (必需)")
            missing_required.append(package)
    
    for package in optional_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"⚠️  {package} (可选)")
            missing_optional.append(package)
    
    if missing_required:
        print(f"\n❌ 缺少必需包，请安装: {' '.join(missing_required)}")
        return False
    
    if missing_optional:
        print(f"\n⚠️  缺少可选包，建议安装: {' '.join(missing_optional)}")
    
    print("\n✅ 依赖检查完成")
    return True

def main():
    """主测试函数"""
    print("=" * 80)
    print("🧪 KKBOX推荐系统优化版本 - 测试脚本")
    print("=" * 80)
    
    # 1. 检查依赖
    if not check_dependencies():
        print("\n❌ 依赖检查失败，请安装缺失的包")
        return
    
    # 2. 测试各个模块
    if not test_individual_modules():
        print("\n❌ 模块测试失败")
        return
    
    # 3. 测试完整系统
    if not test_optimized_system():
        print("\n❌ 完整系统测试失败")
        return
    
    print("\n" + "=" * 80)
    print("🎊 所有测试通过！系统优化成功")
    print("=" * 80)
    
    print("\n📋 接下来的步骤:")
    print("1. 准备真实数据集并放置到 data/raw/ 目录")
    print("2. 修改 config.json 中的配置参数")
    print("3. 运行 python optimized_main.py 进行完整训练")
    print("4. 查看 results/ 目录中的训练结果和报告")

if __name__ == "__main__":
    main()