import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# 设置随机种子
np.random.seed(42)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def main():
    print("==========================================")
    print("        KKBOX音乐推荐挑战赛项目")
    print("==========================================\n")
    
    # 步骤1: 数据探索和预处理
    print("步骤1: 数据探索和预处理")
    print("------------------------------------------")
    from data_preprocessing import load_and_explore_data, preprocess_data
    
    # 检查是否有预处理后的数据
    if os.path.exists('../datasets/processed_train_data.csv'):
        print("发现预处理后的数据，直接加载...")
        processed_data = pd.read_csv('../datasets/processed_train_data.csv')
    else:
        # 加载或创建数据
        print("加载或创建示例数据...")
        train_data = load_and_explore_data()
        # 预处理数据
        processed_data, label_encoders = preprocess_data(train_data)
        # 保存预处理后的数据
        processed_data.to_csv('../datasets/processed_train_data.csv', index=False)
        print("预处理后的数据已保存。")
    
    print(f"预处理后的数据形状: {processed_data.shape}\n")
    
    # 步骤2: 模型训练和评估
    print("步骤2: 模型训练和评估")
    print("------------------------------------------")
    from models import RecommendationModels
    
    # 初始化推荐模型
    rec_models = RecommendationModels(processed_data)
    
    # 准备训练和测试数据
    X_train, X_test, y_train, y_test = rec_models.prepare_data(test_size=0.2)
    
    # 划分验证集用于超参数调优
    from sklearn.model_selection import train_test_split
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # 超参数调优
    print("执行超参数调优...")
    best_params = rec_models.hyperparameter_tuning(X_train_sub, y_train_sub, X_val, y_val)
    
    # 训练所有模型
    print("\n训练所有模型...")
    rec_models.train_lightgbm(X_train, y_train, best_params)
    rec_models.train_matrix_factorization(X_train, y_train)
    rec_models.train_bpr(X_train, y_train)
    
    # 评估所有模型
    print("\n评估所有模型...")
    model_aucs = {}
    model_aucs['lightgbm'] = rec_models.evaluate_model('lightgbm', X_test, y_test)
    model_aucs['matrix_factorization'] = rec_models.evaluate_model('matrix_factorization', X_test, y_test)
    model_aucs['bpr'] = rec_models.evaluate_model('bpr', X_test, y_test)
    
    # 确定最佳模型
    best_model = max(model_aucs, key=model_aucs.get)
    print(f"\n最佳模型: {best_model} (AUC = {model_aucs[best_model]:.4f})")
    
    # 保存模型
    rec_models.save_models()
    
    # 步骤3: 结果分析
    print("\n步骤3: 结果分析")
    print("------------------------------------------")
    from result_analysis import ResultAnalyzer
    
    # 准备预测结果
    predictions = {
        'lightgbm': rec_models.predict_lightgbm(rec_models.models['lightgbm'], X_test),
        'matrix_factorization': rec_models.predict_matrix_factorization(rec_models.models['matrix_factorization'], X_test),
        'bpr': rec_models.predict_bpr(rec_models.models['bpr'], X_test)
    }
    
    # 初始化分析器
    analyzer = ResultAnalyzer()
    analyzer.load_models_and_metrics()
    
    # 特征名称
    feature_columns = ['msno', 'song_id', 'source_system_tab', 'source_screen_name', 'source_type']
    if 'user_song_interaction' in X_test.columns:
        feature_columns.append('user_song_interaction')
    
    # 运行完整分析
    analyzer.run_analysis(y_test, predictions, feature_columns)
    
    print("\n==========================================")
    print("          项目运行完成！")
    print("==========================================")
    print("\n生成的文件:")
    print("1. processed_train_data.csv - 预处理后的数据")
    print("2. models/ - 保存的模型文件")
    print("3. roc_curves.png - ROC曲线比较图")
    print("4. precision_recall_curves.png - 精确率-召回率曲线")
    print("5. model_comparison.png - 模型性能比较图")
    print("6. feature_importance.png - 特征重要性图")
    print("7. confusion_matrix.png - 混淆矩阵图")
    print("8. classification_report.txt - 分类报告")
    print("9. summary_report.md - 项目总结报告")
    print("\n请查看 summary_report.md 获取详细分析结果。")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        print("请检查依赖是否正确安装，并确保环境配置正确。")