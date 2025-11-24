# KKBOX项目数据原始结构报告

## 1. 项目概述
- **项目名称**: KKBOX音乐推荐系统
- **项目类型**: 机器学习/数据科学项目
- **主要目标**: 预测用户是否会重复收听歌曲
- **数据规模**: 大规模数据集（训练集737万+条记录）

## 2. 数据文件结构

### 2.1 原始数据文件位置
```
datasets/data/raw/
├── train.csv              (7,377,419 行)
├── test.csv               (2,556,791 行)
├── members.csv            (34,404 行)
├── songs.csv              (229,632 行)
├── song_extra_info.csv    (229,632 行)
└── sample_submission.csv  (2,556,790 行)
```

### 2.2 数据文件详细结构

#### 2.2.1 训练数据 (train.csv)
| 字段名 | 数据类型 | 字段含义 | 示例值 |
|--------|----------|----------|--------|
| msno | string | 用户唯一标识 | FGtllVqz18+zW3gFW3Y3fw== |
| song_id | string | 歌曲唯一标识 | JHXk3Xq9RQY1V9YnR5Z5QA== |
| source_system_tab | string | 来源系统标签 | my library |
| source_screen_name | string | 来源屏幕名称 | Explore |
| source_type | string | 来源类型 | local-playlist |
| target | int64 | 目标变量（0=不重复，1=重复） | 1 |

#### 2.2.2 测试数据 (test.csv)
| 字段名 | 数据类型 | 字段含义 | 示例值 |
|--------|----------|----------|--------|
| id | int64 | 记录ID | 0 |
| msno | string | 用户唯一标识 | FGtllVqz18+zW3gFW3Y3fw== |
| song_id | string | 歌曲唯一标识 | JHXk3Xq9RQY1V9YnR5Z5QA== |
| source_system_tab | string | 来源系统标签 | my library |
| source_screen_name | string | 来源屏幕名称 | Explore |
| source_type | string | 来源类型 | local-playlist |

#### 2.2.3 用户信息 (members.csv)
| 字段名 | 数据类型 | 字段含义 | 示例值 |
|--------|----------|----------|--------|
| msno | string | 用户唯一标识 | FGtllVqz18+zW3gFW3Y3fw== |
| city | int64 | 用户所在城市 | 1 |
| bd | int64 | 用户年龄 | 0 |
| gender | string | 用户性别 | male |
| registered_via | int64 | 注册方式 | 3 |
| registration_init_time | string | 注册时间 | 20110915 |
| expiration_date | string | 会员到期时间 | 20170915 |

#### 2.2.4 歌曲信息 (songs.csv)
| 字段名 | 数据类型 | 字段含义 | 示例值 |
|--------|----------|----------|--------|
| song_id | string | 歌曲唯一标识 | JHXk3Xq9RQY1V9YnR5Z5QA== |
| song_length | int64 | 歌曲时长（毫秒） | 262185 |
| genre_ids | string | 音乐流派ID | 465 |
| artist_name | string | 艺术家名称 | The Chainsmokers |
| composer | string | 作曲者 | Andrew Taggart |
| lyricist | string | 作词者 | Ashley Frangipane |

#### 2.2.5 歌曲扩展信息 (song_extra_info.csv)
| 字段名 | 数据类型 | 字段含义 | 示例值 |
|--------|----------|----------|--------|
| song_id | string | 歌曲唯一标识 | JHXk3Xq9RQY1V9YnR5Z5QA== |
| name | string | 歌曲名称 | Don't Let Me Down |
| isrc | string | 国际标准录音代码 | USUM71701100 |

### 2.3 数据关联关系

#### 主键-外键关系
- **msno**: 连接 train/test ↔ members 的用户标识
- **song_id**: 连接 train/test ↔ songs ↔ song_extra_info 的歌曲标识

#### 数据关联图
```
train.csv ──┐
            ├── msno ──→ members.csv
            │
test.csv ───┤
            │
            └── song_id ──→ songs.csv ──→ song_extra_info.csv
```

## 3. 数据质量分析

### 3.1 数据规模统计
| 数据集 | 记录数 | 文件大小 | 主要用途 |
|--------|--------|----------|----------|
| train.csv | 7,377,419 | ~1.2GB | 模型训练 |
| test.csv | 2,556,791 | ~400MB | 模型预测 |
| members.csv | 34,404 | ~2MB | 用户特征 |
| songs.csv | 229,632 | ~15MB | 歌曲特征 |
| song_extra_info.csv | 229,632 | ~8MB | 歌曲扩展特征 |

### 3.2 缺失值分析
根据代码分析，主要缺失值集中在：
- **source_screen_name**: 存在较多缺失值
- **source_type**: 存在一定缺失值
- **gender**: 用户性别信息缺失较多
- **composer/lyricist**: 歌曲创作信息部分缺失

### 3.3 数据类型分布
- **字符串类型**: 用户ID、歌曲ID、文本信息
- **数值类型**: 年龄、时长、目标变量
- **日期类型**: 注册时间、到期时间（字符串格式存储）

## 4. 数据存储架构

### 4.1 目录结构
```
datasets/
├── data/
│   ├── raw/           # 原始数据
│   ├── external/      # 外部数据
│   ├── interim/       # 中间处理数据
│   └── processed/     # 最终处理数据
└── processed/         # 处理后的数据集
```

### 4.2 配置管理
配置文件 `config/config.json` 统一管理数据路径：
```json
{
  "data": {
    "train_path": "../datasets/data/raw/train.csv",
    "test_path": "../datasets/data/raw/test.csv",
    "processed_path": "../datasets/processed_train_data.csv"
  }
}
```

## 5. 数据特征总结

### 5.1 用户行为特征
- 收听记录（训练/测试集）
- 来源渠道（系统标签、屏幕名称、类型）
- 重复收听行为（目标变量）

### 5.2 用户画像特征
- 地理位置（城市）
- 人口统计学信息（年龄、性别）
- 会员信息（注册方式、注册时间、到期时间）

### 5.3 歌曲内容特征
- 基本属性（时长、流派）
- 创作信息（艺术家、作曲者、作词者）
- 元数据（歌曲名称、ISRC编码）

## 6. 数据工程挑战

### 6.1 大数据处理
- 训练集超过700万条记录，需要采样处理
- 内存优化需求（使用采样、分块处理）

### 6.2 数据质量问题
- 多个字段存在缺失值
- 部分用户信息不完整
- 歌曲创作信息覆盖率较低

### 6.3 特征工程复杂性
- 多表关联需要高效处理
- 类别特征基数较高，需要编码优化
- 时间特征需要提取和转换

---

**报告生成时间**: 2025-01-20  
**数据版本**: 原始版本 (v1.0)  
**分析工具**: Pandas, Python 3.x