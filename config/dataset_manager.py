"""
数据集管理和下载指导模块
分析KKBOX数据集需求并提供数据集放置指导
"""

import os
import pandas as pd
import numpy as np
import requests
from pathlib import Path
import zipfile
import tarfile
import warnings
warnings.filterwarnings('ignore')

class DatasetManager:
    """数据集管理类"""
    
    def __init__(self, project_root="d:\\Tare_projects\\5481project\\KKBOX"):
        self.project_root = Path(project_root)
        self.data_dir = self.project_root / "datasets" / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.project_root / "datasets"
        
        # 创建必要的目录
        self._create_directories()
        
    def _create_directories(self):
        """创建数据目录结构"""
        directories = [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.project_root / "datasets" / "external",
            self.project_root / "datasets" / "interim",
            self.project_root / "results" / "models"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            
        print("数据目录结构创建完成:")
        for directory in directories:
            print(f"  - {directory}")
    
    def analyze_kkbox_dataset_requirements(self):
        """分析KKBOX数据集需求"""
        print("=== KKBOX数据集需求分析 ===")
        
        # KKBOX音乐推荐挑战赛数据集通常包含以下文件
        dataset_files = {
            "train.csv": {
                "description": "训练数据集，包含用户听歌记录和目标变量",
                "required_columns": ["msno", "song_id", "source_system_tab", 
                                   "source_screen_name", "source_type", "target"],
                "size_estimate": "~1-2GB",
                "samples": "~7.4M records"
            },
            "test.csv": {
                "description": "测试数据集，格式与训练集相同但没有target列",
                "required_columns": ["msno", "song_id", "source_system_tab", 
                                   "source_screen_name", "source_type"],
                "size_estimate": "~2-3GB", 
                "samples": "~2.3M records"
            },
            "songs.csv": {
                "description": "歌曲元数据信息",
                "required_columns": ["song_id", "song_length", "genre_ids", 
                                   "artist_name", "composer", "lyricist"],
                "size_estimate": "~50-100MB",
                "samples": "~2.3M songs"
            },
            "members.csv": {
                "description": "用户信息数据",
                "required_columns": ["msno", "city", "bd", "gender", 
                                   "registered_via", "registration_init_time", "expiration_date"],
                "size_estimate": "~100-200MB",
                "samples": "~34K users"
            },
            "song_extra_info.csv": {
                "description": "歌曲额外信息",
                "required_columns": ["song_id", "isrc", "name"],
                "size_estimate": "~50-100MB"
            }
        }
        
        print("\n数据集文件需求:")
        for filename, info in dataset_files.items():
            print(f"\n📁 {filename}")
            print(f"   描述: {info['description']}")
            print(f"   必需列: {', '.join(info['required_columns'])}")
            print(f"   预估大小: {info['size_estimate']}")
            if 'samples' in info:
                print(f"   样本数: {info['samples']}")
        
        return dataset_files
    
    def get_dataset_download_instructions(self):
        """获取数据集下载指导"""
        print("\n=== KKBOX数据集下载指导 ===")
        
        instructions = {
            "official_source": {
                "name": "Kaggle - KKBOX Music Recommendation Challenge",
                "url": "https://www.kaggle.com/c/kkbox-music-recommendation-challenge/data",
                "description": "官方数据源，包含完整的训练和测试数据"
            },
            "alternative_sources": [
                {
                    "name": "KKBOX Open Data",
                    "url": "https://www.kkbox.com/tw/en/",
                    "description": "KKBOX官方开放数据平台"
                }
            ]
        }
        
        print("\n📥 主要下载源:")
        print(f"   名称: {instructions['official_source']['name']}")
        print(f"   URL: {instructions['official_source']['url']}")
        print(f"   描述: {instructions['official_source']['description']}")
        
        print("\n📋 下载步骤:")
        print("1. 访问Kaggle比赛页面并注册账号")
        print("2. 参加比赛或同意比赛规则")
        print("3. 下载以下文件:")
        print("   - train.csv")
        print("   - test.csv") 
        print("   - songs.csv")
        print("   - members.csv")
        print("   - song_extra_info.csv")
        print("4. 将下载的文件放置在指定目录")
        
        return instructions
    
    def get_dataset_placement_guide(self):
        """获取数据集放置指导"""
        print("\n=== 数据集文件夹放置指导 ===")
        
        # 推荐的目录结构
        directory_structure = {
            "KKBOX/": {
                "data/": {
                    "raw/": [
                        "train.csv",
                        "test.csv", 
                        "songs.csv",
                        "members.csv",
                        "song_extra_info.csv"
                    ],
                    "processed/": [
                        "processed_train_data.csv",
                        "processed_test_data.csv",
                        "user_profiles.csv",
                        "item_profiles.csv"
                    ],
                    "external/": [
                        "additional_features.csv",
                        "external_data.csv"
                    ],
                    "interim/": [
                        "temp_data.csv",
                        "intermediate_results.csv"
                    ]
                },
                "models/": [
                    "lightgbm_model.pkl",
                    "matrix_factorization_model.pkl",
                    "bpr_model.pkl",
                    "dcn_v2_model.pth",
                    "din_model.pth",
                    "transformer_model.pth"
                ],
                "notebooks/": [
                    "data_exploration.ipynb",
                    "model_experiments.ipynb"
                ],
                "src/": [
                    "data_preprocessing.py",
                    "models.py",
                    "deep_learning_models.py",
                    "advanced_data_engineering.py"
                ]
            }
        }
        
        print("\n📁 推荐的目录结构:")
        self._print_directory_structure(directory_structure, indent=2)
        
        print(f"\n🎯 具体放置位置:")
        print(f"原始数据文件应放置在: {self.raw_data_dir}")
        print(f"处理后的数据文件将保存在: {self.processed_data_dir}")
        print(f"模型文件将保存在: {self.data_dir / 'models'}")
        
        return directory_structure
    
    def _print_directory_structure(self, structure, indent=0):
        """打印目录结构"""
        for name, content in structure.items():
            print(" " * indent + f"📁 {name}")
            if isinstance(content, dict):
                self._print_directory_structure(content, indent + 2)
            elif isinstance(content, list):
                for item in content:
                    print(" " * (indent + 2) + f"📄 {item}")
    
    def validate_dataset_files(self):
        """验证数据集文件"""
        print("\n=== 数据集文件验证 ===")
        
        required_files = [
            "train.csv",
            "test.csv", 
            "songs.csv",
            "members.csv",
            "song_extra_info.csv"
        ]
        
        validation_results = {}
        
        for file_name in required_files:
            file_path = self.raw_data_dir / file_name
            if file_path.exists():
                try:
                    # 尝试读取文件的前几行
                    df = pd.read_csv(file_path, nrows=5)
                    file_size = file_path.stat().st_size / (1024 * 1024)  # MB
                    
                    validation_results[file_name] = {
                        "exists": True,
                        "readable": True,
                        "size_mb": round(file_size, 2),
                        "columns": list(df.columns),
                        "sample_shape": df.shape,
                        "path": str(file_path)
                    }
                    
                    print(f"✅ {file_name}")
                    print(f"   路径: {file_path}")
                    print(f"   大小: {file_size:.2f} MB")
                    print(f"   列数: {len(df.columns)}")
                    print(f"   列名: {', '.join(df.columns[:3])}{'...' if len(df.columns) > 3 else ''}")
                    
                except Exception as e:
                    validation_results[file_name] = {
                        "exists": True,
                        "readable": False,
                        "error": str(e),
                        "path": str(file_path)
                    }
                    print(f"❌ {file_name} - 读取错误: {e}")
            else:
                validation_results[file_name] = {
                    "exists": False,
                    "path": str(file_path)
                }
                print(f"❌ {file_name} - 文件不存在")
                print(f"   期望路径: {file_path}")
        
        return validation_results
    
    def create_sample_dataset_if_missing(self):
        """如果缺少数据集，创建示例数据"""
        print("\n=== 创建示例数据集 ===")
        
        # 检查是否存在训练数据
        train_path = self.raw_data_dir / "train.csv"
        if not train_path.exists():
            print("未找到原始训练数据，创建示例数据集...")
            
            # 创建示例训练数据
            sample_size = 10000
            np.random.seed(42)
            
            # 生成用户ID
            users = [f'user_{i:06d}' for i in range(2000)]
            # 生成歌曲ID
            songs = [f'song_{i:06d}' for i in range(5000)]
            # 生成系统标签
            source_tabs = ['explore', 'my library', 'search', 'radio', 'listen with']
            # 生成屏幕名称
            screen_names = ['Local playlist more', 'My library', 'Online playlist more', 'Album more', 'Search']
            # 生成来源类型
            source_types = ['local-library', 'online-playlist', 'album', 'song', 'radio']
            
            # 生成数据
            data = {
                'msno': np.random.choice(users, sample_size),
                'song_id': np.random.choice(songs, sample_size),
                'source_system_tab': np.random.choice(source_tabs, sample_size),
                'source_screen_name': np.random.choice(screen_names, sample_size),
                'source_type': np.random.choice(source_types, sample_size),
                'target': np.random.binomial(1, 0.3, sample_size)  # 30%的正样本比例
            }
            
            sample_df = pd.DataFrame(data)
            sample_df.to_csv(train_path, index=False)
            
            print(f"✅ 示例训练数据已创建: {train_path}")
            print(f"   样本数: {len(sample_df)}")
            print(f"   特征数: {len(sample_df.columns)}")
            
            # 创建示例测试数据
            test_path = self.raw_data_dir / "test.csv"
            test_data = data.copy()
            del test_data['target']
            test_df = pd.DataFrame(test_data)
            test_df.to_csv(test_path, index=False)
            
            print(f"✅ 示例测试数据已创建: {test_path}")
            
            return True
        else:
            print("✅ 训练数据已存在")
            return False
    
    def generate_data_loading_script(self):
        """生成数据加载脚本"""
        print("\n=== 生成数据加载脚本 ===")
        
        script_content = '''"""
数据加载配置脚本
用于配置数据集路径和加载参数
"""

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path("d:/Tare_projects/5481project/KKBOX")

# 数据目录配置
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"

# 数据文件路径配置
TRAIN_DATA_PATH = RAW_DATA_DIR / "train.csv"
TEST_DATA_PATH = RAW_DATA_DIR / "test.csv"
SONGS_DATA_PATH = RAW_DATA_DIR / "songs.csv"
MEMBERS_DATA_PATH = RAW_DATA_DIR / "members.csv"
SONG_EXTRA_INFO_PATH = RAW_DATA_DIR / "song_extra_info.csv"

# 处理后的数据路径
PROCESSED_TRAIN_PATH = PROCESSED_DATA_DIR / "processed_train_data.csv"
PROCESSED_TEST_PATH = PROCESSED_DATA_DIR / "processed_test_data.csv"

def get_data_paths():
    """获取所有数据路径的字典"""
    return {
        "train": TRAIN_DATA_PATH,
        "test": TEST_DATA_PATH,
        "songs": SONGS_DATA_PATH,
        "members": MEMBERS_DATA_PATH,
        "song_extra_info": SONG_EXTRA_INFO_PATH,
        "processed_train": PROCESSED_TRAIN_PATH,
        "processed_test": PROCESSED_TEST_PATH
    }

def check_data_availability():
    """检查数据文件是否可用"""
    paths = get_data_paths()
    availability = {}
    
    for name, path in paths.items():
        availability[name] = path.exists()
        if not path.exists():
            print(f"⚠️  数据文件不存在: {path}")
        else:
            print(f"✅ 数据文件存在: {path}")
    
    return availability

if __name__ == "__main__":
    print("检查数据文件可用性...")
    availability = check_data_availability()
    
    missing_files = [name for name, exists in availability.items() if not exists]
    if missing_files:
        print(f"\\n缺少 {len(missing_files)} 个数据文件:")
        for file_name in missing_files:
            print(f"  - {file_name}")
    else:
        print("\\n✅ 所有数据文件都存在！")
'''
        
        script_path = self.project_root / "data_config.py"
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        print(f"✅ 数据加载脚本已创建: {script_path}")
        return script_path

def main():
    """主函数"""
    print("=== KKBOX数据集管理器 ===")
    
    # 初始化数据集管理器
    manager = DatasetManager()
    
    # 分析数据集需求
    dataset_requirements = manager.analyze_kkbox_dataset_requirements()
    
    # 获取下载指导
    download_instructions = manager.get_dataset_download_instructions()
    
    # 获取放置指导
    placement_guide = manager.get_dataset_placement_guide()
    
    # 验证现有文件
    validation_results = manager.validate_dataset_files()
    
    # 创建示例数据（如果需要）
    created_sample = manager.create_sample_dataset_if_missing()
    
    # 生成数据加载脚本
    script_path = manager.generate_data_loading_script()
    
    print("\n=== 总结 ===")
    print("1. ✅ 数据目录结构已创建")
    print("2. ✅ 数据集需求分析完成")
    print("3. ✅ 下载指导已提供")
    print("4. ✅ 文件放置指导已提供")
    print("5. ✅ 现有文件已验证")
    if created_sample:
        print("6. ✅ 示例数据集已创建")
    print("7. ✅ 数据加载脚本已生成")
    
    print(f"\n📁 数据根目录: {manager.data_dir}")
    print(f"📄 配置脚本: {script_path}")
    
    print("\n📋 下一步操作:")
    print("1. 根据下载指导获取KKBOX数据集")
    print("2. 将数据文件放置在指定目录")
    print("3. 运行数据验证确保文件正确")
    print("4. 开始模型训练和实验")

if __name__ == "__main__":
    main()