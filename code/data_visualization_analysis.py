#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据可视化与结构分析脚本
生成数据规模、特征类型、缺失值分布、相关性的可视化图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DataVisualizationAnalyzer:
    def __init__(self, data_dir="datasets/data/raw", output_dir="results/visualizations"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.data = {}
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置图表样式
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def load_datasets(self):
        """加载所有数据集"""
        print("🔄 开始加载数据集...")
        
        datasets = {
            'train': 'train.csv',
            'test': 'test.csv',
            'members': 'members.csv',
            'songs': 'songs.csv',
            'song_extra_info': 'song_extra_info.csv'
        }
        
        for name, filename in datasets.items():
            file_path = os.path.join(self.data_dir, filename)
            if os.path.exists(file_path):
                print(f"📂 加载 {name} 数据集...")
                
                # 对训练数据进行采样以提高处理速度
                if name == 'train':
                    df = pd.read_csv(file_path, nrows=50000)  # 采样5万条
                else:
                    df = pd.read_csv(file_path)
                
                self.data[name] = df
                print(f"✅ {name}: {df.shape}")
            else:
                print(f"❌ 文件不存在: {file_path}")
    
    def analyze_data_structure(self):
        """分析数据结构"""
        print("\n📊 分析数据结构...")
        
        structure_info = {}
        
        for name, df in self.data.items():
            info = {
                'shape': df.shape,
                'columns': list(df.columns),
                'dtypes': df.dtypes.to_dict(),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
                'missing_values': df.isnull().sum().to_dict(),
                'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
                'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': list(df.select_dtypes(include=['object']).columns),
                'duplicate_rows': df.duplicated().sum()
            }
            structure_info[name] = info
        
        return structure_info
    
    def create_data_overview_visualization(self):
        """创建数据概览可视化"""
        print("\n🎨 生成数据概览可视化...")
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('KKBOX Dataset Overview Analysis', fontsize=16, fontweight='bold')
        
        # 1. 数据集规模对比
        ax1 = axes[0, 0]
        dataset_sizes = {name: len(df) for name, df in self.data.items()}
        ax1.bar(dataset_sizes.keys(), dataset_sizes.values(), color='skyblue')
        ax1.set_title('Dataset Size Comparison')
        ax1.set_ylabel('Number of Records')
        ax1.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for i, v in enumerate(dataset_sizes.values()):
            ax1.text(i, v + max(dataset_sizes.values())*0.01, f'{v:,}', 
                    ha='center', va='bottom')
        
        # 2. 特征数量对比
        ax2 = axes[0, 1]
        feature_counts = {name: len(df.columns) for name, df in self.data.items()}
        ax2.bar(feature_counts.keys(), feature_counts.values(), color='lightgreen')
        ax2.set_title('Feature Count Distribution')
        ax2.set_ylabel('Number of Features')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 数据类型分布（以训练集为例）
        ax3 = axes[0, 2]
        if 'train' in self.data:
            dtype_counts = self.data['train'].dtypes.value_counts()
            ax3.pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%',
                   colors=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
            ax3.set_title('Training Set Data Type Distribution')
        
        # 4. 缺失值分布
        ax4 = axes[1, 0]
        if 'train' in self.data:
            missing_data = self.data['train'].isnull().sum()
            missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
            if len(missing_data) > 0:
                missing_data.plot(kind='bar', ax=ax4, color='salmon')
                ax4.set_title('Missing Value Distribution in Training Set')
                ax4.set_ylabel('Missing Value Count')
                ax4.tick_params(axis='x', rotation=45)
            else:
                ax4.text(0.5, 0.5, '无缺失值', ha='center', va='center', 
                         transform=ax4.transAxes, fontsize=12)
                ax4.set_title('训练集缺失值分布')
        
        # 5. 目标变量分布（训练集）
        ax5 = axes[1, 1]
        if 'train' in self.data and 'target' in self.data['train'].columns:
            target_counts = self.data['train']['target'].value_counts()
            labels = ['不重复收听', '重复收听']
            colors = ['#ff9999', '#66b3ff']
            ax5.pie(target_counts.values, labels=labels, autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax5.set_title('Target Variable Distribution')
        
        # 6. 内存使用对比
        ax6 = axes[1, 2]
        memory_usage = {name: df.memory_usage(deep=True).sum() / 1024 / 1024 
                       for name, df in self.data.items()}
        ax6.bar(memory_usage.keys(), memory_usage.values(), color='orange')
        ax6.set_title('Memory Usage Comparison')
        ax6.set_ylabel('Memory Usage (MB)')
        ax6.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, '数据集概览分析.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 数据概览可视化已保存: {output_path}")
    
    def create_missing_value_analysis(self):
        """创建缺失值分析可视化"""
        print("\n🔍 生成缺失值分析...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Missing Value Analysis', fontsize=16, fontweight='bold')
        
        # 1. 缺失值热力图
        ax1 = axes[0, 0]
        if 'train' in self.data:
            missing_matrix = self.data['train'].isnull()
            sns.heatmap(missing_matrix, cbar=True, yticklabels=False, 
                       cmap='viridis', ax=ax1)
            ax1.set_title('Missing Value Heatmap')
        
        # 2. 各数据集缺失值对比
        ax2 = axes[0, 1]
        missing_comparison = {}
        for name, df in self.data.items():
            missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            missing_comparison[name] = missing_pct
        
        ax2.bar(missing_comparison.keys(), missing_comparison.values(), color='lightcoral')
        ax2.set_title('Missing Value Comparison Across Datasets')
        ax2.set_ylabel('Missing Rate (%)')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 训练集各特征缺失值详细分布
        ax3 = axes[1, 0]
        if 'train' in self.data:
            missing_by_feature = self.data['train'].isnull().sum()
            missing_by_feature = missing_by_feature[missing_by_feature > 0].sort_values(ascending=False)
            if len(missing_by_feature) > 0:
                missing_by_feature.plot(kind='bar', ax=ax3, color='tomato')
                ax3.set_title('Missing Value Count by Feature')
                ax3.set_ylabel('Missing Count')
                ax3.tick_params(axis='x', rotation=45)
            else:
                ax3.text(0.5, 0.5, '无缺失值', ha='center', va='center', 
                         transform=ax3.transAxes, fontsize=12)
                ax3.set_title('Missing Value Count by Feature')
        
        # 4. 缺失值比例分布
        ax4 = axes[1, 1]
        if 'train' in self.data:
            missing_pct_by_feature = (self.data['train'].isnull().sum() / len(self.data['train']) * 100)
            missing_pct_by_feature = missing_pct_by_feature[missing_pct_by_feature > 0].sort_values(ascending=False)
            if len(missing_pct_by_feature) > 0:
                missing_pct_by_feature.plot(kind='bar', ax=ax4, color='orange')
                ax4.set_title('Missing Value Percentage by Feature')
                ax4.set_ylabel('Missing Value Percentage (%)')
                ax4.tick_params(axis='x', rotation=45)
            else:
                ax4.text(0.5, 0.5, '无缺失值', ha='center', va='center', 
                         transform=ax4.transAxes, fontsize=12)
                ax4.set_title('训练集各特征缺失值比例')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, '缺失值分析.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 缺失值分析已保存: {output_path}")
    
    def create_feature_analysis(self):
        """创建特征分析可视化"""
        print("\n⚡ 生成特征分析...")
        
        if 'train' not in self.data:
            print("❌ 训练集不存在，跳过特征分析")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Feature Analysis', fontsize=16, fontweight='bold')
        
        train_df = self.data['train']
        
        # 1. 数值型特征分布
        ax1 = axes[0, 0]
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            numeric_cols[:4].to_series().apply(lambda x: train_df[x].hist(bins=30, ax=ax1, alpha=0.7))
            ax1.set_title('Numeric Feature Distribution')
            ax1.legend(numeric_cols[:4])
        else:
            ax1.text(0.5, 0.5, '无数值型特征', ha='center', va='center', 
                     transform=ax1.transAxes, fontsize=12)
            ax1.set_title('Numeric Feature Distribution')
        
        # 2. 类别型特征分布
        ax2 = axes[0, 1]
        categorical_cols = train_df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            # 显示前3个类别型特征的唯一值数量
            unique_counts = [train_df[col].nunique() for col in categorical_cols[:3]]
            ax2.bar(categorical_cols[:3], unique_counts, color='lightblue')
            ax2.set_title('Unique Value Count by Categorical Feature')
            ax2.set_ylabel('Unique Value Count')
            ax2.tick_params(axis='x', rotation=45)
        else:
            ax2.text(0.5, 0.5, '无类别型特征', ha='center', va='center', 
                     transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Unique Value Count by Categorical Feature')
        
        # 3. 来源系统标签分布
        ax3 = axes[0, 2]
        if 'source_system_tab' in train_df.columns:
            source_counts = train_df['source_system_tab'].value_counts().head(10)
            source_counts.plot(kind='bar', ax=ax3, color='lightgreen')
            ax3.set_title('Source System Tab Distribution (Top 10)')
            ax3.set_ylabel('Count')
            ax3.tick_params(axis='x', rotation=45)
        
        # 4. 来源类型分布
        ax4 = axes[1, 0]
        if 'source_type' in train_df.columns:
            type_counts = train_df['source_type'].value_counts().head(10)
            type_counts.plot(kind='bar', ax=ax4, color='salmon')
            ax4.set_title('Source Type Distribution (Top 10)')
            ax4.set_ylabel('Count')
            ax4.tick_params(axis='x', rotation=45)
        
        # 5. 不同来源系统的重复收听率
        ax5 = axes[1, 1]
        if 'source_system_tab' in train_df.columns and 'target' in train_df.columns:
            target_by_source = train_df.groupby('source_system_tab')['target'].mean().sort_values(ascending=False).head(10)
            target_by_source.plot(kind='bar', ax=ax5, color='purple')
            ax5.set_title('Repeat Listening Rate by Source System')
            ax5.set_ylabel('Repeat Listening Rate')
            ax5.tick_params(axis='x', rotation=45)
        
        # 6. 特征相关性热力图（数值型特征）
        ax6 = axes[1, 2]
        numeric_data = train_df.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 1:
            correlation_matrix = numeric_data.corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                       ax=ax6, fmt='.2f')
            ax6.set_title('Numeric Feature Correlation Heatmap')
        else:
            ax6.text(0.5, 0.5, '数值型特征不足', ha='center', va='center', 
                     transform=ax6.transAxes, fontsize=12)
            ax6.set_title('Numeric Feature Correlation Heatmap')
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, '特征分析.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 特征分析已保存: {output_path}")
    
    def generate_structure_report(self, structure_info):
        """生成结构化描述报告"""
        print("\n📋 生成结构化描述报告...")
        
        report = {
            "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "数据集概览": {}
        }
        
        for name, info in structure_info.items():
            dataset_report = {
                "数据集名称": name,
                "存储路径": f"{self.data_dir}/{name}.csv",
                "数据规模": {
                    "行数": info['shape'][0],
                    "列数": info['shape'][1]
                },
                "内存使用": f"{info['memory_usage_mb']:.2f} MB",
                "重复行数": info['duplicate_rows'],
                "特征类型": {
                    "数值型特征": info['numeric_columns'],
                    "类别型特征": info['categorical_columns']
                },
                "关键特征说明": self._get_feature_descriptions(name),
                "缺失值统计": {
                    "总缺失值": sum(info['missing_values'].values()),
                    "缺失值分布": {k: v for k, v in info['missing_values'].items() if v > 0}
                },
                "异常值统计": self._detect_outliers(name)
            }
            
            report["数据集概览"][name] = dataset_report
        
        # 保存报告
        report_path = os.path.join(self.output_dir, '..', 'reports', '数据集结构描述.json')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"✅ 结构化描述报告已保存: {report_path}")
        return report
    
    def _get_feature_descriptions(self, dataset_name):
        """获取特征描述"""
        descriptions = {
            'train': {
                'msno': '用户唯一标识符',
                'song_id': '歌曲唯一标识符', 
                'source_system_tab': '来源系统标签',
                'source_screen_name': '来源屏幕名称',
                'source_type': '来源类型',
                'target': '目标变量(0=不重复收听, 1=重复收听)'
            },
            'test': {
                'id': '记录ID',
                'msno': '用户唯一标识符',
                'song_id': '歌曲唯一标识符',
                'source_system_tab': '来源系统标签', 
                'source_screen_name': '来源屏幕名称',
                'source_type': '来源类型'
            },
            'members': {
                'msno': '用户唯一标识符',
                'city': '用户所在城市',
                'bd': '用户年龄',
                'gender': '用户性别',
                'registered_via': '注册方式',
                'registration_init_time': '注册时间',
                'expiration_date': '会员到期时间'
            },
            'songs': {
                'song_id': '歌曲唯一标识符',
                'song_length': '歌曲时长(毫秒)',
                'genre_ids': '音乐流派ID',
                'artist_name': '艺术家名称',
                'composer': '作曲者',
                'lyricist': '作词者'
            },
            'song_extra_info': {
                'song_id': '歌曲唯一标识符',
                'name': '歌曲名称',
                'isrc': '国际标准录音代码'
            }
        }
        
        return descriptions.get(dataset_name, {})
    
    def _detect_outliers(self, dataset_name):
        """检测异常值"""
        if dataset_name not in self.data:
            return {}
        
        df = self.data[dataset_name]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_info = {}
        
        for col in numeric_cols:
            if df[col].dtype in ['int64', 'float64']:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
                outliers_info[col] = {
                    "异常值数量": len(outliers),
                    "异常值比例": f"{len(outliers) / len(df) * 100:.2f}%",
                    "正常值范围": [lower_bound, upper_bound]
                }
        
        return outliers_info
    
    def run_complete_analysis(self):
        """运行完整分析流程"""
        print("🚀 开始数据可视化与结构分析...")
        
        # 1. 加载数据集
        self.load_datasets()
        
        # 2. 分析数据结构
        structure_info = self.analyze_data_structure()
        
        # 3. 生成可视化图表
        self.create_data_overview_visualization()
        self.create_missing_value_analysis()
        self.create_feature_analysis()
        
        # 4. 生成结构化报告
        report = self.generate_structure_report(structure_info)
        
        print("\n✅ 数据可视化与结构分析完成!")
        print(f"📁 输出目录: {self.output_dir}")
        
        return structure_info, report

if __name__ == "__main__":
    analyzer = DataVisualizationAnalyzer()
    structure_info, report = analyzer.run_complete_analysis()