import json
import pandas as pd
from datetime import datetime

def create_comprehensive_report():
    """创建综合模型评估报告"""
    
    # 读取模型性能数据
    with open('../results/reports/model_performance_report.json', 'r', encoding='utf-8') as f:
        performance_data = json.load(f)
    
    # 创建对比表格
    models_data = performance_data['Model_Evaluation_Results']
    
    # 转换为DataFrame便于分析
    df = pd.DataFrame(models_data).T
    
    # 添加排名信息
    df['AUC_Rank'] = df['auc'].rank(ascending=False).astype(int)
    df['Accuracy_Rank'] = df['accuracy'].rank(ascending=False).astype(int)
    df['F1_Rank'] = df['f1'].rank(ascending=False).astype(int)
    
    # 计算综合排名
    df['Overall_Rank'] = (df['AUC_Rank'] + df['Accuracy_Rank'] + df['F1_Rank']) / 3
    df['Overall_Rank'] = df['Overall_Rank'].rank().astype(int)
    
    # 格式化百分比
    percentage_columns = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    for col in percentage_columns:
        df[f'{col}_percent'] = (df[col] * 100).round(2).astype(str) + '%'
    
    # 生成详细分析报告
    report = {
        "报告生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "项目名称": "KKBOX用户流失预测模型评估",
        "评估模型数量": len(models_data),
        "模型性能对比": {},
        "关键发现": {},
        "推荐方案": {},
        "详细分析": {}
    }
    
    # 模型性能对比
    for model in df.index:
        report["模型性能对比"][model] = {
            "准确率": f"{df.loc[model, 'accuracy_percent']}",
            "精确率": f"{df.loc[model, 'precision_percent']}",
            "召回率": f"{df.loc[model, 'recall_percent']}",
            "F1分数": f"{df.loc[model, 'f1_percent']}",
            "AUC分数": f"{df.loc[model, 'auc_percent']}",
            "AUC排名": int(df.loc[model, 'AUC_Rank']),
            "准确率排名": int(df.loc[model, 'Accuracy_Rank']),
            "F1排名": int(df.loc[model, 'F1_Rank']),
            "综合排名": int(df.loc[model, 'Overall_Rank'])
        }
    
    # 关键发现
    best_model = df['Overall_Rank'].idxmin()
    best_auc = df['auc'].idxmax()
    best_accuracy = df['accuracy'].idxmax()
    best_f1 = df['f1'].idxmax()
    
    report["关键发现"] = {
        "最佳综合模型": best_model,
        "最高AUC模型": best_auc,
        "最高准确率模型": best_accuracy,
        "最高F1分数模型": best_f1,
        "平均AUC": f"{df['auc'].mean():.4f}",
        "平均准确率": f"{df['accuracy'].mean():.4f}",
        "模型性能差异": {
            "AUC范围": f"{df['auc'].min():.4f} - {df['auc'].max():.4f}",
            "准确率范围": f"{df['accuracy'].min():.4f} - {df['accuracy'].max():.4f}",
            "F1范围": f"{df['f1'].min():.4f} - {df['f1'].max():.4f}"
        }
    }
    
    # 推荐方案
    report["推荐方案"] = {
        "生产环境推荐": best_model,
        "推荐理由": f"{best_model}在综合评估中表现最佳，AUC达到{df.loc[best_auc, 'auc']:.4f}，准确率为{df.loc[best_accuracy, 'accuracy']:.4f}",
        "备选方案": df.nsmallest(2, 'Overall_Rank').index.tolist()[1],
        "部署建议": {
            "立即部署": best_model,
            "A/B测试": [best_model, df.nsmallest(2, 'Overall_Rank').index.tolist()[1]],
            "监控指标": ["AUC", "准确率", "F1分数", "响应时间"]
        }
    }
    
    # 详细分析
    report["详细分析"] = {
        "模型类型分析": {
            "深度学习模型": {
                "模型": ["DIN", "DCN V2"],
                "平均AUC": f"{df.loc[['DIN', 'DCN V2'], 'auc'].mean():.4f}",
                "平均准确率": f"{df.loc[['DIN', 'DCN V2'], 'accuracy'].mean():.4f}",
                "优势": "能够捕捉复杂的非线性关系和特征交互"
            },
            "传统机器学习": {
                "模型": ["LightGBM", "Logistic Regression"],
                "平均AUC": f"{df.loc[['LightGBM', 'Logistic Regression'], 'auc'].mean():.4f}",
                "平均准确率": f"{df.loc[['LightGBM', 'Logistic Regression'], 'accuracy'].mean():.4f}",
                "优势": "训练速度快，可解释性强，资源消耗低"
            }
        },
        "性能基准对比": {
            "行业基准": {
                "优秀AUC": "> 0.75",
                "良好AUC": "0.65-0.75",
                "一般AUC": "0.55-0.65"
            },
            "当前表现": {
                "最佳AUC": f"{df['auc'].max():.4f}",
                "平均AUC": f"{df['auc'].mean():.4f}",
                "评级": "良好水平"
            }
        },
        "改进建议": {
            "短期优化": [
                "特征工程优化，增加用户行为序列特征",
                "超参数调优，特别是深度学习模型",
                "数据预处理改进，处理缺失值和异常值"
            ],
            "长期改进": [
                "模型集成，结合多个模型的优势",
                "在线学习机制，适应数据分布变化",
                "多任务学习，同时预测多个相关指标"
            ]
        }
    }
    
    # 保存报告
    with open('../results/reports/comprehensive_model_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    # 生成Excel格式的对比表格
    excel_data = []
    for model in df.index:
        excel_data.append({
            "模型名称": model,
            "准确率": df.loc[model, 'accuracy_percent'],
            "精确率": df.loc[model, 'precision_percent'],
            "召回率": df.loc[model, 'recall_percent'],
            "F1分数": df.loc[model, 'f1_percent'],
            "AUC分数": df.loc[model, 'auc_percent'],
            "AUC排名": int(df.loc[model, 'AUC_Rank']),
            "准确率排名": int(df.loc[model, 'Accuracy_Rank']),
            "F1排名": int(df.loc[model, 'F1_Rank']),
            "综合排名": int(df.loc[model, 'Overall_Rank'])
        })
    
    excel_df = pd.DataFrame(excel_data)
    excel_df = excel_df.sort_values('综合排名')
    
    # 保存Excel文件
    excel_df.to_excel('../results/reports/model_comparison_table.xlsx', index=False, engine='openpyxl')
    
    print("✅ 综合模型评估报告生成完成!")
    print(f"📊 最佳模型: {best_model}")
    print(f"📈 最高AUC: {df.loc[best_auc, 'auc']:.4f}")
    print(f"🎯 最高准确率: {df.loc[best_accuracy, 'accuracy']:.4f}")
    print(f"📁 报告位置: ../results/reports/")
    print("   - comprehensive_model_report.json (详细JSON报告)")
    print("   - model_comparison_table.xlsx (Excel对比表格)")
    
    return report

if __name__ == "__main__":
    report = create_comprehensive_report()