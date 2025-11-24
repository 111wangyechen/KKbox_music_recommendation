"""
数据加载配置脚本
用于配置数据集路径和加载参数
"""

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path("d:/Tare_projects/5481project/KKBOX")

# 数据目录配置
DATA_DIR = PROJECT_ROOT / "datasets" / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets"
MODEL_DIR = PROJECT_ROOT / "results" / "models"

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
        print(f"\n缺少 {len(missing_files)} 个数据文件:")
        for file_name in missing_files:
            print(f"  - {file_name}")
    else:
        print("\n✅ 所有数据文件都存在！")
