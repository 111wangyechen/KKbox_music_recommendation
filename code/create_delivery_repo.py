import os
import shutil
from pathlib import Path

def create_delivery_repo():
    """创建交付文件夹并复制所有必要文件"""
    
    # 源路径和目标路径
    base_path = Path("D:/Tare_projects/5481project/KKBOX")
    repo_path = Path("D:/Tare_projects/5481project/KKBOX/code/repo")
    
    # 创建子目录结构
    subdirs = [
        "code",
        "results/reports", 
        "results/visualizations",
        "config",
        "docs"
    ]
    
    for subdir in subdirs:
        (repo_path / subdir).mkdir(parents=True, exist_ok=True)
    
    # 1. 复制今天训练用到的主要代码文件
    code_files = [
        "code/main.py",
        "code/models.py", 
        "code/hyperparameter_tuning.py",
        "code/hyperparameter_visualization.py",
        "code/lightgbm_full_dataset_training.py",
        "code/update_model_comparison.py",
        "code/data_preprocessing.py",
        "code/create_visualizations.py"
    ]
    
    print("🔄 复制训练代码文件...")
    for file_path in code_files:
        src = base_path / file_path
        dst = repo_path / file_path
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ 已复制: {file_path}")
        else:
            print(f"⚠️  文件不存在: {file_path}")
    
    # 2. 复制结果分析图片
    viz_files = [
        "results/visualizations/lightgbm_hyperparameter_analysis.png",
        "results/visualizations/lightgbm_parameter_interactions.png", 
        "results/visualizations/updated_model_comparison_with_optimized_lightgbm.png",
        "results/visualizations/model_comparison.png",
        "results/visualizations/detailed_metrics_analysis.png"
    ]
    
    print("\n🔄 复制可视化图片...")
    for file_path in viz_files:
        src = base_path / file_path
        dst = repo_path / file_path
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ 已复制: {file_path}")
        else:
            print(f"⚠️  文件不存在: {file_path}")
    
    # 3. 复制最终技术文档
    doc_files = [
        "results/reports/KKBOX项目最终总结报告.md",
        "results/reports/任务完成对照表.md", 
        "results/reports/updated_model_comparison_summary.md",
        "results/reports/updated_model_performance_report.json",
        "results/reports/lightgbm_hyperparameter_optimization_report.md",
        "results/reports/KKBOX技术文档.md"
    ]
    
    print("\n🔄 复制技术文档...")
    for file_path in doc_files:
        src = base_path / file_path
        dst = repo_path / file_path
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ 已复制: {file_path}")
        else:
            print(f"⚠️  文件不存在: {file_path}")
    
    # 4. 复制配置文件
    config_files = [
        "config/config.json",
        "config/data_config.py"
    ]
    
    print("\n🔄 复制配置文件...")
    for file_path in config_files:
        src = base_path / file_path
        dst = repo_path / file_path
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ 已复制: {file_path}")
        else:
            print(f"⚠️  文件不存在: {file_path}")
    
    # 5. 创建交付说明文档
    delivery_readme = """# KKBOX音乐推荐系统项目交付文件

## 📁 文件夹结构说明

### 📝 代码文件 (code/)
- `main.py` - 主程序入口
- `models.py` - 模型定义文件
- `hyperparameter_tuning.py` - 超参数调优脚本
- `hyperparameter_visualization.py` - 超参数可视化脚本
- `lightgbm_full_dataset_training.py` - LightGBM全数据集训练
- `update_model_comparison.py` - 模型对比更新脚本
- `data_preprocessing.py` - 数据预处理脚本
- `create_visualizations.py` - 可视化生成脚本

### 📊 结果分析图片 (results/visualizations/)
- `lightgbm_hyperparameter_analysis.png` - LightGBM超参数分析图
- `lightgbm_parameter_interactions.png` - 超参数交互关系图
- `updated_model_comparison_with_optimized_lightgbm.png` - 更新后的模型对比图
- `model_comparison.png` - 原始模型对比图
- `detailed_metrics_analysis.png` - 详细指标分析图

### 📋 技术文档 (results/reports/)
- `KKBOX项目最终总结报告.md` - **主要交付文档** - 按任务要求完整总结
- `任务完成对照表.md` - 任务要求与完成情况对照
- `updated_model_comparison_summary.md` - 更新后模型对比总结
- `updated_model_performance_report.json` - 完整性能数据
- `lightgbm_hyperparameter_optimization_report.md` - LightGBM优化报告
- `KKBOX技术文档.md` - 完整技术文档

### ⚙️ 配置文件 (config/)
- `config.json` - 项目配置文件
- `data_config.py` - 数据配置脚本

## 🎯 PPT制作建议

### 核心亮点
1. **最佳模型**: LightGBM (Optimized) - AUC 0.7376
2. **性能提升**: 超参数调优带来7.8%的AUC提升
3. **完整流程**: 从数据预处理到模型优化的完整pipeline
4. **科学方法**: 12组超参数组合系统性调优

### 推荐PPT结构
1. **项目概述** - 数据集规模、任务目标
2. **数据预处理** - 缺失值处理、特征工程
3. **模型选择** - 4种算法对比
4. **超参数调优** - 调优过程和结果
5. **最终结果** - 最佳模型性能
6. **技术亮点** - 创新点和价值

### 关键图片使用建议
- 使用 `lightgbm_hyperparameter_analysis.png` 展示调优效果
- 使用 `updated_model_comparison_with_optimized_lightgbm.png` 展示模型对比
- 使用 `detailed_metrics_analysis.png` 展示详细指标

## 📞 联系信息
如有技术问题，请参考技术文档或联系开发团队。

---
*生成时间: 2025-11-18*
*项目版本: v2.0*
"""
    
    with open(repo_path / "README.md", 'w', encoding='utf-8') as f:
        f.write(delivery_readme)
    
    print("\n✅ 交付说明文档已创建: README.md")
    
    # 6. 统计复制结果
    print("\n📊 交付文件统计:")
    total_files = 0
    for root, dirs, files in os.walk(repo_path):
        for file in files:
            if not file.startswith('.'):  # 排除隐藏文件
                total_files += 1
                rel_path = os.path.relpath(os.path.join(root, file), repo_path)
                file_size = os.path.getsize(os.path.join(root, file)) / 1024  # KB
                print(f"   📄 {rel_path} ({file_size:.1f} KB)")
    
    print(f"\n🎉 交付完成! 总计 {total_files} 个文件")
    print(f"📁 交付文件夹路径: {repo_path}")
    
    return repo_path

if __name__ == "__main__":
    create_delivery_repo()