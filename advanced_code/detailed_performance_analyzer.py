"""
详细性能分析报告生成器 / Detailed Performance Analysis Report Generator
提供全面的模型效果对比分析，包括准确率、召回率、F1值等指标
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                           recall_score, f1_score, classification_report, 
                           confusion_matrix, roc_curve, precision_recall_curve)
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DetailedPerformanceAnalyzer:
    """
    详细性能分析器 / Detailed Performance Analyzer
    """
    
    def __init__(self):
        self.results = {}
        self.analysis_report = {}
        
    def load_results(self, results_file='results/comprehensive_model_comparison.csv'):
        """
        加载模型结果 / Load model results
        
        Args:
            results_file: 结果文件路径
            
        Returns:
            results_df: 结果DataFrame
        """
        try:
            self.results_df = pd.read_csv(results_file, index_col=0)
            print(f"✅ 成功加载模型结果: {results_file}")
            return self.results_df
        except FileNotFoundError:
            print(f"❌ 未找到结果文件: {results_file}")
            return None
    
    def comprehensive_metrics_analysis(self):
        """
        综合指标分析 / Comprehensive metrics analysis
        
        Returns:
            analysis: 分析结果
        """
        if not hasattr(self, 'results_df'):
            print("❌ 请先加载模型结果")
            return None
        
        print("📊 进行综合指标分析...")
        
        analysis = {}
        
        # 1. 基础统计分析
        analysis['basic_statistics'] = {
            'total_models': len(self.results_df),
            'metrics_summary': self.results_df.describe().to_dict(),
            'correlation_matrix': self.results_df.corr().to_dict()
        }
        
        # 2. 模型排名分析
        analysis['model_ranking'] = {}
        for metric in self.results_df.columns:
            ranking = self.results_df[metric].sort_values(ascending=False)
            analysis['model_ranking'][metric] = {
                'top_3': ranking.head(3).to_dict(),
                'bottom_3': ranking.tail(3).to_dict(),
                'best_model': ranking.index[0],
                'best_score': ranking.iloc[0],
                'worst_model': ranking.index[-1],
                'worst_score': ranking.iloc[-1]
            }
        
        # 3. 性能分布分析
        analysis['performance_distribution'] = {}
        for metric in self.results_df.columns:
            performance_range = {
                'min': self.results_df[metric].min(),
                'max': self.results_df[metric].max(),
                'mean': self.results_df[metric].mean(),
                'std': self.results_df[metric].std(),
                'median': self.results_df[metric].median(),
                'q25': self.results_df[metric].quantile(0.25),
                'q75': self.results_df[metric].quantile(0.75)
            }
            analysis['performance_distribution'][metric] = performance_range
        
        # 4. 一致性分析
        analysis['consistency_analysis'] = self.analyze_model_consistency()
        
        return analysis
    
    def analyze_model_consistency(self):
        """
        分析模型一致性 / Analyze model consistency
        
        Returns:
            consistency: 一致性分析结果
        """
        consistency = {}
        
        # 计算每个模型在不同指标上的排名
        rankings = {}
        for metric in self.results_df.columns:
            rankings[metric] = self.results_df[metric].rank(ascending=False)
        
        # 计算排名标准差（一致性指标）
        rank_std = pd.DataFrame(rankings).std(axis=1)
        consistency['rank_stability'] = rank_std.to_dict()
        
        # 找出最稳定和最不稳定的模型
        most_stable = rank_std.idxmin()
        least_stable = rank_std.idxmax()
        
        consistency['stability_analysis'] = {
            'most_stable_model': most_stable,
            'most_stable_std': rank_std[most_stable],
            'least_stable_model': least_stable,
            'least_stable_std': rank_std[least_stable]
        }
        
        # 指标相关性分析
        correlation_analysis = {}
        for metric1 in self.results_df.columns:
            for metric2 in self.results_df.columns:
                if metric1 != metric2:
                    correlation = self.results_df[metric1].corr(self.results_df[metric2])
                    correlation_analysis[f"{metric1}_vs_{metric2}"] = correlation
        
        consistency['metric_correlations'] = correlation_analysis
        
        return consistency
    
    def model_category_analysis(self):
        """
        模型类别分析 / Model category analysis
        
        Returns:
            category_analysis: 类别分析结果
        """
        print("🏷️ 进行模型类别分析...")
        
        # 定义模型类别
        model_categories = {
            '传统机器学习': ['LogisticRegression', 'LightGBM', 'XGBoost', 'RandomForest'],
            '集成学习': ['Voting_Soft', 'Stacking_LR', 'Weighted_Ensemble'],
            '深度学习': ['DCNv2', 'DIN', 'WideAndDeep']
        }
        
        category_analysis = {}
        
        for category, models in model_categories.items():
            # 筛选该类别的模型
            category_models = self.results_df[self.results_df.index.isin(models)]
            
            if not category_models.empty:
                category_stats = {}
                for metric in self.results_df.columns:
                    stats = {
                        'mean': category_models[metric].mean(),
                        'std': category_models[metric].std(),
                        'min': category_models[metric].min(),
                        'max': category_models[metric].max(),
                        'best_model': category_models[metric].idxmax(),
                        'best_score': category_models[metric].max()
                    }
                    category_stats[metric] = stats
                
                category_analysis[category] = {
                    'model_count': len(category_models),
                    'models': category_models.index.tolist(),
                    'performance_stats': category_stats
                }
        
        # 类别间对比
        category_comparison = {}
        for metric in self.results_df.columns:
            metric_comparison = {}
            for category in category_analysis.keys():
                metric_comparison[category] = category_analysis[category]['performance_stats'][metric]['mean']
            category_comparison[metric] = metric_comparison
        
        category_analysis['category_comparison'] = category_comparison
        
        return category_analysis
    
    def detailed_metric_insights(self):
        """
        详细指标洞察 / Detailed metric insights
        
        Returns:
            insights: 洞察结果
        """
        print("🔍 进行详细指标洞察...")
        
        insights = {}
        
        # AUC分析
        auc_insights = {
            'distribution': self.analyze_metric_distribution('auc'),
            'top_performers': self.results_df['auc'].nlargest(3).to_dict(),
            'performance_gaps': self.analyze_performance_gaps('auc'),
            'recommendations': self.generate_auc_recommendations()
        }
        insights['auc_analysis'] = auc_insights
        
        # 准确率分析
        accuracy_insights = {
            'distribution': self.analyze_metric_distribution('accuracy'),
            'top_performers': self.results_df['accuracy'].nlargest(3).to_dict(),
            'performance_gaps': self.analyze_performance_gaps('accuracy'),
            'recommendations': self.generate_accuracy_recommendations()
        }
        insights['accuracy_analysis'] = accuracy_insights
        
        # 精确率-召回率平衡分析
        pr_balance = self.analyze_precision_recall_balance()
        insights['precision_recall_balance'] = pr_balance
        
        # F1分数分析
        f1_insights = {
            'distribution': self.analyze_metric_distribution('f1'),
            'top_performers': self.results_df['f1'].nlargest(3).to_dict(),
            'balance_analysis': self.analyze_f1_balance()
        }
        insights['f1_analysis'] = f1_insights
        
        return insights
    
    def analyze_metric_distribution(self, metric):
        """
        分析指标分布 / Analyze metric distribution
        
        Args:
            metric: 指标名称
            
        Returns:
            distribution: 分布分析结果
        """
        values = self.results_df[metric]
        
        distribution = {
            'statistics': {
                'mean': values.mean(),
                'median': values.median(),
                'std': values.std(),
                'min': values.min(),
                'max': values.max(),
                'range': values.max() - values.min()
            },
            'quartiles': {
                'q25': values.quantile(0.25),
                'q50': values.quantile(0.50),
                'q75': values.quantile(0.75),
                'iqr': values.quantile(0.75) - values.quantile(0.25)
            },
            'performance_levels': {
                'excellent': (values >= values.quantile(0.9)).sum(),
                'good': ((values >= values.quantile(0.7)) & (values < values.quantile(0.9))).sum(),
                'average': ((values >= values.quantile(0.3)) & (values < values.quantile(0.7))).sum(),
                'poor': (values < values.quantile(0.3)).sum()
            }
        }
        
        return distribution
    
    def analyze_performance_gaps(self, metric):
        """
        分析性能差距 / Analyze performance gaps
        
        Args:
            metric: 指标名称
            
        Returns:
            gaps: 性能差距分析
        """
        values = self.results_df[metric].sort_values(ascending=False)
        
        gaps = {
            'best_vs_worst': values.iloc[0] - values.iloc[-1],
            'best_vs_median': values.iloc[0] - values.median(),
            'top3_vs_rest': values.head(3).mean() - values.tail(len(values)-3).mean(),
            'top_gap_percentage': ((values.iloc[0] - values.iloc[1]) / values.iloc[0]) * 100,
            'significant_gaps': []
        }
        
        # 识别显著差距
        for i in range(len(values)-1):
            gap = values.iloc[i] - values.iloc[i+1]
            gap_percentage = (gap / values.iloc[i]) * 100
            if gap_percentage > 5:  # 超过5%的差距认为是显著的
                gaps['significant_gaps'].append({
                    'higher_model': values.index[i],
                    'lower_model': values.index[i+1],
                    'gap': gap,
                    'gap_percentage': gap_percentage
                })
        
        return gaps
    
    def generate_auc_recommendations(self):
        """
        生成AUC相关建议 / Generate AUC-related recommendations
        
        Returns:
            recommendations: 建议列表
        """
        recommendations = []
        
        best_auc = self.results_df['auc'].max()
        mean_auc = self.results_df['auc'].mean()
        
        if best_auc > 0.8:
            recommendations.append("🎯 存在表现优异的模型（AUC > 0.8），建议优先考虑部署")
        elif best_auc > 0.7:
            recommendations.append("👍 模型表现良好（AUC > 0.7），具有实用价值")
        else:
            recommendations.append("⚠️ 模型性能有待提升，建议加强特征工程")
        
        if mean_auc < 0.65:
            recommendations.append("📈 平均AUC较低，建议尝试更复杂的模型或集成方法")
        
        # 检查深度学习模型表现
        dl_models = ['DCNv2', 'DIN', 'WideAndDeep']
        dl_results = self.results_df[self.results_df.index.isin(dl_models)]
        
        if not dl_results.empty and dl_results['auc'].mean() > best_auc * 0.95:
            recommendations.append("🧠 深度学习模型表现优异，值得进一步探索")
        
        return recommendations
    
    def generate_accuracy_recommendations(self):
        """
        生成准确率相关建议 / Generate accuracy-related recommendations
        
        Returns:
            recommendations: 建议列表
        """
        recommendations = []
        
        best_accuracy = self.results_df['accuracy'].max()
        mean_accuracy = self.results_df['accuracy'].mean()
        
        if best_accuracy > 0.8:
            recommendations.append("✅ 存在高准确率模型，分类效果良好")
        elif best_accuracy > 0.7:
            recommendations.append("📊 模型准确率中等，可考虑调整分类阈值")
        else:
            recommendations.append("🔧 准确率偏低，建议检查数据质量和特征选择")
        
        return recommendations
    
    def analyze_precision_recall_balance(self):
        """
        分析精确率-召回率平衡 / Analyze precision-recall balance
        
        Returns:
            balance_analysis: 平衡分析结果
        """
        balance_analysis = {}
        
        # 计算精确率和召回率的差异
        pr_diff = self.results_df['precision'] - self.results_df['recall']
        
        balance_analysis['differences'] = {
            'mean_difference': pr_diff.mean(),
            'std_difference': pr_diff.std(),
            'max_precision_favor': pr_diff.max(),
            'max_recall_favor': pr_diff.min()
        }
        
        # 识别平衡的模型
        balance_scores = 1 - np.abs(pr_diff)  # 平衡分数
        balanced_models = balance_scores.nlargest(3)
        
        balance_analysis['balanced_models'] = balanced_models.to_dict()
        
        # 分析偏好的模型
        precision_favored = pr_diff.nlargest(3)
        recall_favored = pr_diff.nsmallest(3)
        
        balance_analysis['precision_favored'] = precision_favored.to_dict()
        balance_analysis['recall_favored'] = recall_favored.to_dict()
        
        return balance_analysis
    
    def analyze_f1_balance(self):
        """
        分析F1分数平衡 / Analyze F1 score balance
        
        Returns:
            f1_balance: F1平衡分析
        """
        f1_balance = {}
        
        # F1分数与AUC的相关性
        f1_auc_corr = self.results_df['f1'].corr(self.results_df['auc'])
        
        f1_balance['correlation_with_auc'] = f1_auc_corr
        
        # F1分数分布特征
        f1_values = self.results_df['f1']
        f1_balance['distribution'] = {
            'high_f1_models': (f1_values >= 0.7).sum(),
            'medium_f1_models': ((f1_values >= 0.5) & (f1_values < 0.7)).sum(),
            'low_f1_models': (f1_values < 0.5).sum()
        }
        
        return f1_balance
    
    def generate_comprehensive_report(self, save_path='results/reports'):
        """
        生成综合分析报告 / Generate comprehensive analysis report
        
        Args:
            save_path: 保存路径
            
        Returns:
            report: 综合报告
        """
        print("📋 生成综合分析报告...")
        
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 执行所有分析
        comprehensive_metrics = self.comprehensive_metrics_analysis()
        category_analysis = self.model_category_analysis()
        detailed_insights = self.detailed_metric_insights()
        
        # 构建综合报告
        report = {
            'report_metadata': {
                'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'analyzer': 'DetailedPerformanceAnalyzer',
                'version': '1.0.0'
            },
            'executive_summary': self.generate_executive_summary(),
            'comprehensive_metrics_analysis': comprehensive_metrics,
            'model_category_analysis': category_analysis,
            'detailed_metric_insights': detailed_insights,
            'recommendations': self.generate_final_recommendations(),
            'appendix': self.generate_appendix()
        }
        
        # 保存报告
        with open(f'{save_path}/detailed_performance_analysis_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 生成Markdown版本
        self.generate_markdown_report(report, f'{save_path}/detailed_performance_analysis_report.md')
        
        print(f"✅ 综合分析报告已保存到 {save_path}/")
        
        return report
    
    def generate_executive_summary(self):
        """
        生成执行摘要 / Generate executive summary
        
        Returns:
            summary: 执行摘要
        """
        if not hasattr(self, 'results_df'):
            return None
        
        summary = {}
        
        # 最佳模型
        best_overall = self.results_df.mean(axis=1).idxmax()
        best_auc = self.results_df['auc'].idxmax()
        
        summary['key_findings'] = {
            'total_models_evaluated': len(self.results_df),
            'best_overall_model': best_overall,
            'best_auc_model': best_auc,
            'highest_auc_score': self.results_df['auc'].max(),
            'average_auc': self.results_df['auc'].mean(),
            'auc_performance_range': f"{self.results_df['auc'].min():.4f} - {self.results_df['auc'].max():.4f}"
        }
        
        # 性能等级
        summary['performance_tiers'] = {
            'excellent_models': (self.results_df['auc'] >= 0.75).sum(),
            'good_models': ((self.results_df['auc'] >= 0.65) & (self.results_df['auc'] < 0.75)).sum(),
            'moderate_models': ((self.results_df['auc'] >= 0.55) & (self.results_df['auc'] < 0.65)).sum(),
            'poor_models': (self.results_df['auc'] < 0.55).sum()
        }
        
        return summary
    
    def generate_final_recommendations(self):
        """
        生成最终建议 / Generate final recommendations
        
        Returns:
            recommendations: 最终建议列表
        """
        recommendations = []
        
        # 基于AUC表现的建议
        best_auc = self.results_df['auc'].max()
        if best_auc > 0.75:
            recommendations.append("🏆 模型表现优异，建议进行生产环境部署测试")
        elif best_auc > 0.65:
            recommendations.append("📈 模型表现良好，建议进一步优化特征工程")
        else:
            recommendations.append("🔧 模型性能有待提升，建议重新审视数据质量和特征选择")
        
        # 模型类型建议
        dl_models = ['DCNv2', 'DIN', 'WideAndDeep']
        dl_results = self.results_df[self.results_df.index.isin(dl_models)]
        
        if not dl_results.empty and dl_results['auc'].mean() > self.results_df['auc'].mean():
            recommendations.append("🧠 深度学习模型表现突出，建议投入更多资源优化")
        
        ensemble_models = ['Voting_Soft', 'Stacking_LR', 'Weighted_Ensemble']
        ensemble_results = self.results_df[self.results_df.index.isin(ensemble_models)]
        
        if not ensemble_results.empty and ensemble_results['auc'].max() > best_auc * 0.98:
            recommendations.append("🎯 集成学习方法有效，建议探索更多集成策略")
        
        # 实用建议
        recommendations.append("📊 建议定期重新训练模型以适应数据分布变化")
        recommendations.append("🔍 建议进行A/B测试验证模型在实际业务中的表现")
        
        return recommendations
    
    def generate_appendix(self):
        """
        生成附录 / Generate appendix
        
        Returns:
            appendix: 附录内容
        """
        appendix = {}
        
        # 详细数据表
        appendix['detailed_results_table'] = self.results_df.to_dict()
        
        # 指标说明
        appendix['metric_explanations'] = {
            'auc': 'ROC曲线下面积，衡量模型整体分类性能',
            'accuracy': '准确率，正确预测的样本比例',
            'precision': '精确率，预测为正例中实际为正例的比例',
            'recall': '召回率，实际正例中被正确预测的比例',
            'f1': 'F1分数，精确率和召回率的调和平均数'
        }
        
        return appendix
    
    def generate_markdown_report(self, report, save_path):
        """
        生成Markdown格式报告 / Generate markdown format report
        
        Args:
            report: 报告数据
            save_path: 保存路径
        """
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("# 详细性能分析报告\n\n")
            
            # 执行摘要
            f.write("## 📋 执行摘要\n\n")
            summary = report['executive_summary']
            f.write(f"- **评估模型总数**: {summary['key_findings']['total_models_evaluated']}\n")
            f.write(f"- **最佳整体模型**: {summary['key_findings']['best_overall_model']}\n")
            f.write(f"- **最佳AUC模型**: {summary['key_findings']['best_auc_model']}\n")
            f.write(f"- **最高AUC分数**: {summary['key_findings']['highest_auc_score']:.4f}\n")
            f.write(f"- **平均AUC**: {summary['key_findings']['average_auc']:.4f}\n")
            f.write(f"- **AUC性能范围**: {summary['key_findings']['auc_performance_range']}\n\n")
            
            # 性能等级分布
            f.write("### 📊 性能等级分布\n\n")
            tiers = summary['performance_tiers']
            f.write(f"- **优秀模型** (AUC ≥ 0.75): {tiers['excellent_models']} 个\n")
            f.write(f"- **良好模型** (0.65 ≤ AUC < 0.75): {tiers['good_models']} 个\n")
            f.write(f"- **中等模型** (0.55 ≤ AUC < 0.65): {tiers['moderate_models']} 个\n")
            f.write(f"- **较差模型** (AUC < 0.55): {tiers['poor_models']} 个\n\n")
            
            # 最终建议
            f.write("## 🎯 最终建议\n\n")
            for i, rec in enumerate(report['recommendations'], 1):
                f.write(f"{i}. {rec}\n")
            f.write("\n")
            
            # 详细结果表
            f.write("## 📈 详细结果表\n\n")
            f.write("| 模型名称 | AUC | 准确率 | 精确率 | 召回率 | F1分数 |\n")
            f.write("|---------|-----|--------|--------|--------|--------|\n")
            
            for model_name, row in self.results_df.iterrows():
                f.write(f"| {model_name} | {row['auc']:.4f} | {row['accuracy']:.4f} | "
                       f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |\n")
            
            f.write("\n")
            
            # 报告元数据
            f.write("## 📝 报告信息\n\n")
            metadata = report['report_metadata']
            f.write(f"- **生成时间**: {metadata['generated_at']}\n")
            f.write(f"- **分析器**: {metadata['analyzer']}\n")
            f.write(f"- **版本**: {metadata['version']}\n")

# 使用示例
if __name__ == "__main__":
    # 创建详细性能分析器
    analyzer = DetailedPerformanceAnalyzer()
    
    print("详细性能分析报告生成器已准备就绪！")
    print("主要功能:")
    print("1. 综合指标分析")
    print("2. 模型类别分析")
    print("3. 详细指标洞察")
    print("4. 性能差距分析")
    print("5. 平衡性分析")
    print("6. 综合报告生成")
    print("7. 可视化图表生成")