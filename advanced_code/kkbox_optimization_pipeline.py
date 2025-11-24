"""
KKBOX音乐推荐系统优化执行脚本 / KKBOX Music Recommendation System Optimization Execution Script
集成所有优化组件，执行完整的模型优化流程
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
try:
    from enhanced_feature_engineering import AdvancedFeatureEngineer
    from ensemble_optimization import EnsembleOptimizer
    from advanced_deep_learning_models import DeepLearningRecommender
    from comprehensive_model_comparison import ComprehensiveModelComparison
    from detailed_performance_analyzer import DetailedPerformanceAnalyzer
except ImportError as e:
    print(f"⚠️ 导入模块失败: {e}")
    print("请确保所有模块文件都在同一目录下")

class KKBOXOptimizationPipeline:
    """
    KKBOX优化流水线 / KKBOX Optimization Pipeline
    """
    
    def __init__(self, data_path='data/train.csv'):
        """
        初始化优化流水线
        
        Args:
            data_path: 数据文件路径
        """
        self.data_path = data_path
        self.results = {}
        self.pipeline_start_time = datetime.now()
        
        print("🚀 KKBOX音乐推荐系统优化流水线启动")
        print(f"📅 开始时间: {self.pipeline_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
    
    def load_and_prepare_data(self):
        """
        加载和准备数据 / Load and prepare data
        """
        print("\n📊 步骤1: 数据加载和准备")
        print("-" * 30)
        
        try:
            # 读取数据
            df = pd.read_csv(self.data_path)
            print(f"✅ 成功加载数据: {df.shape}")
            
            # 基础数据清洗
            df = self.basic_data_cleaning(df)
            print(f"✅ 数据清洗完成: {df.shape}")
            
            # 创建必要的目录
            os.makedirs('results', exist_ok=True)
            os.makedirs('results/reports', exist_ok=True)
            os.makedirs('models', exist_ok=True)
            os.makedirs('models/deep_learning', exist_ok=True)
            
            return df
            
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            return None
    
    def basic_data_cleaning(self, df):
        """
        基础数据清洗 / Basic data cleaning
        
        Args:
            df: 原始数据
            
        Returns:
            cleaned_df: 清洗后的数据
        """
        # 处理缺失值
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        
        # 处理分类变量的缺失值
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            df[col] = df[col].fillna('unknown')
        
        # 移除重复行
        df = df.drop_duplicates()
        
        return df
    
    def execute_feature_engineering(self, df):
        """
        执行特征工程 / Execute feature engineering
        
        Args:
            df: 原始数据
            
        Returns:
            engineered_df: 特征工程后的数据
        """
        print("\n🔧 步骤2: 高级特征工程")
        print("-" * 30)
        
        try:
            # 创建特征工程器
            feature_engineer = AdvancedFeatureEngineer()
            
            # 执行特征工程
            engineered_df = feature_engineer.fit_transform(df)
            
            print(f"✅ 特征工程完成")
            print(f"   原始特征数: {df.shape[1]}")
            print(f"   工程后特征数: {engineered_df.shape[1]}")
            print(f"   新增特征数: {engineered_df.shape[1] - df.shape[1]}")
            
            # 保存特征工程结果
            engineered_df.to_csv('results/engineered_features.csv', index=False)
            print("✅ 特征工程结果已保存")
            
            return engineered_df
            
        except Exception as e:
            print(f"❌ 特征工程失败: {e}")
            return df
    
    def execute_ensemble_optimization(self, X, y):
        """
        执行集成学习优化 / Execute ensemble optimization
        
        Args:
            X: 特征数据
            y: 目标变量
        """
        print("\n🎯 步骤3: 集成学习优化")
        print("-" * 30)
        
        try:
            # 创建集成优化器
            ensemble_optimizer = EnsembleOptimizer()
            
            # 执行集成优化
            ensemble_results = ensemble_optimizer.optimize_ensembles(X, y)
            
            print("✅ 集成学习优化完成")
            print(f"   评估的集成方法数: {len(ensemble_results)}")
            
            # 保存集成结果
            ensemble_results_df = pd.DataFrame(ensemble_results).T
            ensemble_results_df.to_csv('results/ensemble_results.csv')
            print("✅ 集成学习结果已保存")
            
            self.results['ensemble'] = ensemble_results
            
            return ensemble_results
            
        except Exception as e:
            print(f"❌ 集成学习优化失败: {e}")
            return {}
    
    def execute_deep_learning_models(self, X, y):
        """
        执行深度学习模型 / Execute deep learning models
        
        Args:
            X: 特征数据
            y: 目标变量
        """
        print("\n🧠 步骤4: 深度学习模型")
        print("-" * 30)
        
        try:
            # 创建深度学习推荐器
            dl_recommender = DeepLearningRecommender()
            
            # 执行深度学习模型训练
            dl_results = dl_recommender.train_all_models(X, y)
            
            print("✅ 深度学习模型训练完成")
            print(f"   训练的模型数: {len(dl_results)}")
            
            # 保存深度学习结果
            dl_results_df = pd.DataFrame(dl_results).T
            dl_results_df.to_csv('results/deep_learning_results.csv')
            print("✅ 深度学习结果已保存")
            
            self.results['deep_learning'] = dl_results
            
            return dl_results
            
        except Exception as e:
            print(f"❌ 深度学习模型训练失败: {e}")
            return {}
    
    def execute_comprehensive_comparison(self, X, y):
        """
        执行综合模型对比 / Execute comprehensive model comparison
        
        Args:
            X: 特征数据
            y: 目标变量
        """
        print("\n📊 步骤5: 综合模型对比")
        print("-" * 30)
        
        try:
            # 创建综合对比器
            model_comparison = ComprehensiveModelComparison()
            
            # 执行综合对比
            comparison_results = model_comparison.run_comprehensive_comparison(X, y)
            
            print("✅ 综合模型对比完成")
            print(f"   对比的模型数: {len(comparison_results)}")
            
            # 保存对比结果
            comparison_results_df = pd.DataFrame(comparison_results).T
            comparison_results_df.to_csv('results/comprehensive_model_comparison.csv')
            print("✅ 综合对比结果已保存")
            
            self.results['comparison'] = comparison_results
            
            return comparison_results
            
        except Exception as e:
            print(f"❌ 综合模型对比失败: {e}")
            return {}
    
    def execute_performance_analysis(self):
        """
        执行性能分析 / Execute performance analysis
        """
        print("\n🔍 步骤6: 详细性能分析")
        print("-" * 30)
        
        try:
            # 创建性能分析器
            analyzer = DetailedPerformanceAnalyzer()
            
            # 加载对比结果
            results_df = analyzer.load_results('results/comprehensive_model_comparison.csv')
            
            if results_df is not None:
                # 生成综合报告
                analysis_report = analyzer.generate_comprehensive_report()
                
                print("✅ 详细性能分析完成")
                print("   生成的报告文件:")
                print("   - detailed_performance_analysis_report.json")
                print("   - detailed_performance_analysis_report.md")
                
                self.results['performance_analysis'] = analysis_report
                
                return analysis_report
            else:
                print("❌ 无法加载模型结果，跳过性能分析")
                return None
                
        except Exception as e:
            print(f"❌ 性能分析失败: {e}")
            return None
    
    def generate_final_summary(self):
        """
        生成最终总结 / Generate final summary
        """
        print("\n📋 步骤7: 生成最终总结")
        print("-" * 30)
        
        pipeline_end_time = datetime.now()
        duration = pipeline_end_time - self.pipeline_start_time
        
        summary = {
            'pipeline_summary': {
                'start_time': self.pipeline_start_time.strftime('%Y-%m-%d %H:%M:%S'),
                'end_time': pipeline_end_time.strftime('%Y-%m-%d %H:%M:%S'),
                'duration_minutes': duration.total_seconds() / 60,
                'completed_steps': len(self.results)
            },
            'key_results': {},
            'best_models': {},
            'recommendations': []
        }
        
        # 提取关键结果
        if 'comparison' in self.results:
            comparison_df = pd.DataFrame(self.results['comparison']).T
            
            # 最佳模型
            summary['best_models'] = {
                'best_auc': comparison_df['auc'].idxmax(),
                'best_auc_score': comparison_df['auc'].max(),
                'best_accuracy': comparison_df['accuracy'].idxmax(),
                'best_f1': comparison_df['f1'].idxmax()
            }
            
            summary['key_results']['comparison'] = {
                'total_models': len(comparison_df),
                'auc_range': f"{comparison_df['auc'].min():.4f} - {comparison_df['auc'].max():.4f}",
                'mean_auc': comparison_df['auc'].mean()
            }
        
        # 生成建议
        summary['recommendations'] = self.generate_pipeline_recommendations()
        
        # 保存总结
        import json
        with open('results/reports/optimization_summary.json', 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        # 打印总结
        self.print_final_summary(summary)
        
        return summary
    
    def generate_pipeline_recommendations(self):
        """
        生成流水线建议 / Generate pipeline recommendations
        """
        recommendations = []
        
        if 'comparison' in self.results:
            comparison_df = pd.DataFrame(self.results['comparison']).T
            best_auc = comparison_df['auc'].max()
            
            if best_auc > 0.75:
                recommendations.append("🏆 模型优化效果显著，建议进行生产部署")
            elif best_auc > 0.65:
                recommendations.append("📈 模型性能良好，建议进一步调优")
            else:
                recommendations.append("🔧 模型性能有待提升，建议重新审视特征工程")
        
        if 'ensemble' in self.results:
            recommendations.append("🎯 集成学习方法有效，建议探索更多集成策略")
        
        if 'deep_learning' in self.results:
            recommendations.append("🧠 深度学习模型训练完成，建议进行超参数优化")
        
        recommendations.append("📊 建议定期重新训练模型以适应数据变化")
        recommendations.append("🔍 建议进行A/B测试验证实际业务效果")
        
        return recommendations
    
    def print_final_summary(self, summary):
        """
        打印最终总结 / Print final summary
        """
        print("\n" + "=" * 60)
        print("🎉 KKBOX音乐推荐系统优化流水线完成")
        print("=" * 60)
        
        pipeline_info = summary['pipeline_summary']
        print(f"⏱️  总耗时: {pipeline_info['duration_minutes']:.2f} 分钟")
        print(f"📋 完成步骤数: {pipeline_info['completed_steps']}")
        
        if 'best_models' in summary:
            best_models = summary['best_models']
            print(f"\n🏆 最佳模型:")
            print(f"   AUC最佳: {best_models['best_auc']} ({best_models['best_auc_score']:.4f})")
            print(f"   准确率最佳: {best_models['best_accuracy']}")
            print(f"   F1最佳: {best_models['best_f1']}")
        
        if 'key_results' in summary and 'comparison' in summary['key_results']:
            key_results = summary['key_results']['comparison']
            print(f"\n📊 关键结果:")
            print(f"   评估模型总数: {key_results['total_models']}")
            print(f"   AUC范围: {key_results['auc_range']}")
            print(f"   平均AUC: {key_results['mean_auc']:.4f}")
        
        print(f"\n💡 建议:")
        for i, rec in enumerate(summary['recommendations'], 1):
            print(f"   {i}. {rec}")
        
        print(f"\n📁 生成的文件:")
        print(f"   - results/engineered_features.csv")
        print(f"   - results/ensemble_results.csv")
        print(f"   - results/deep_learning_results.csv")
        print(f"   - results/comprehensive_model_comparison.csv")
        print(f"   - results/reports/detailed_performance_analysis_report.json")
        print(f"   - results/reports/detailed_performance_analysis_report.md")
        print(f"   - results/reports/optimization_summary.json")
        
        print("\n" + "=" * 60)
    
    def run_full_pipeline(self):
        """
        运行完整流水线 / Run full pipeline
        """
        try:
            # 步骤1: 数据加载和准备
            df = self.load_and_prepare_data()
            if df is None:
                return False
            
            # 步骤2: 特征工程
            engineered_df = self.execute_feature_engineering(df)
            
            # 准备训练数据
            # 这里需要根据实际数据结构调整
            # 假设最后一列是目标变量
            X = engineered_df.iloc[:, :-1]
            y = engineered_df.iloc[:, -1]
            
            # 数据分割
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # 步骤3: 集成学习优化
            self.execute_ensemble_optimization(X_train, y_train)
            
            # 步骤4: 深度学习模型
            self.execute_deep_learning_models(X_train, y_train)
            
            # 步骤5: 综合模型对比
            self.execute_comprehensive_comparison(X_train, y_train)
            
            # 步骤6: 性能分析
            self.execute_performance_analysis()
            
            # 步骤7: 最终总结
            self.generate_final_summary()
            
            return True
            
        except Exception as e:
            print(f"❌ 流水线执行失败: {e}")
            return False

# 主函数
def main():
    """
    主函数 / Main function
    """
    print("🎵 KKBOX音乐推荐系统优化流水线")
    print("🚀 开始执行完整的模型优化流程...")
    
    # 创建优化流水线
    pipeline = KKBOXOptimizationPipeline()
    
    # 运行完整流水线
    success = pipeline.run_full_pipeline()
    
    if success:
        print("\n✅ 优化流水线执行成功！")
        print("📊 请查看 results/ 目录下的详细报告")
    else:
        print("\n❌ 优化流水线执行失败，请检查错误信息")
    
    return success

if __name__ == "__main__":
    main()