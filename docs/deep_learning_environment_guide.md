# 深度学习环境配置指南
# Deep Learning Environment Setup Guide for KKBOX Recommendation System

## 环境要求 / Environment Requirements

### Python版本 / Python Version
- Python 3.8 - 3.11 (推荐 3.9)

### 核心深度学习框架 / Core Deep Learning Frameworks

#### TensorFlow / Keras
```bash
# 安装TensorFlow (GPU支持已集成到主包中)
pip install tensorflow==2.13.0

# 注意: tensorflow-gpu包已从TensorFlow 2.1开始弃用
# GPU支持现在已集成到主tensorflow包中

# 验证安装
python -c "import tensorflow as tf; print(f'TensorFlow版本: {tf.__version__}'); print(f'GPU可用: {len(tf.config.list_physical_devices(\"GPU\")) > 0}')"
```

#### PyTorch
```bash
# CPU版本
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

# GPU版本 (CUDA 11.7)
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2+cu117 -f https://download.pytorch.org/whl/torch_stable.html

# 验证安装
python -c "import torch; print(torch.__version__)"
```

### 推荐系统专用库 / Recommendation System Libraries

#### DeepCTR (深度学习推荐系统框架)
```bash
pip install deepctr==0.9.0
```

#### RecBole (推荐系统库)
```bash
pip install recbole==1.1.1
```

### 数据处理与特征工程 / Data Processing & Feature Engineering
```bash
# 数据处理
pip install pandas==2.0.3
pip install numpy==1.24.3
pip install scipy==1.11.1

# 特征工程
pip install scikit-learn==1.3.0
pip install featuretools==1.30.0

# 数据可视化
pip install matplotlib==3.7.2
pip install seaborn==0.12.2
pip install plotly==5.15.0
```

### 模型训练与优化 / Model Training & Optimization
```bash
# 传统机器学习模型
pip install lightgbm==4.0.0
pip install xgboost==1.7.6
pip install catboost==1.2

# 超参数优化
pip install optuna==3.3.0
pip install hyperopt==0.2.7

# 模型解释
pip install shap==0.42.1
pip install eli5==0.13.0
```

### GPU支持 (可选) / GPU Support (Optional)

#### CUDA Toolkit
```bash
# 下载并安装CUDA Toolkit 11.7或11.8
# https://developer.nvidia.com/cuda-downloads
```

#### cuDNN
```bash
# 下载并安装cuDNN 8.6或更高版本
# https://developer.nvidia.com/cudnn
```

#### 验证GPU支持
```python
import tensorflow as tf
print("GPU Available: ", tf.config.list_physical_devices('GPU'))

import torch
print("CUDA Available: ", torch.cuda.is_available())
```

### 系统依赖 / System Dependencies

#### Windows
```bash
# 安装Microsoft Visual C++ Redistributable
# 安装CUDA Toolkit (如果使用GPU)
```

#### Linux
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install python3-dev
sudo apt-get install build-essential

# CentOS/RHEL
sudo yum groupinstall "Development Tools"
sudo yum install python3-devel
```

### 验证安装 / Installation Verification

创建验证脚本 `verify_environment.py`:
```python
def verify_environment():
    """验证深度学习环境配置"""
    
    print("=== 深度学习环境验证 ===")
    
    # 检查Python版本
    import sys
    print(f"Python版本: {sys.version}")
    
    # 检查核心库
    libraries = {
        'tensorflow': 'TensorFlow',
        'torch': 'PyTorch',
        'deepctr': 'DeepCTR',
        'recbole': 'RecBole',
        'lightgbm': 'LightGBM',
        'xgboost': 'XGBoost',
        'sklearn': 'Scikit-learn',
        'pandas': 'Pandas',
        'numpy': 'NumPy'
    }
    
    for lib, name in libraries.items():
        try:
            module = __import__(lib)
            version = getattr(module, '__version__', 'Unknown')
            print(f"✓ {name}: {version}")
        except ImportError:
            print(f"✗ {name}: 未安装")
    
    # 检查GPU支持
    try:
        import tensorflow as tf
        gpu_devices = tf.config.list_physical_devices('GPU')
        print(f"TensorFlow GPU支持: {'是' if gpu_devices else '否'}")
    except:
        print("TensorFlow GPU支持: 无法检测")
    
    try:
        import torch
        print(f"PyTorch CUDA支持: {'是' if torch.cuda.is_available() else '否'}")
    except:
        print("PyTorch CUDA支持: 无法检测")

if __name__ == "__main__":
    verify_environment()
```

### 常见问题解决 / Common Issues

#### 1. CUDA版本不匹配
```bash
# 检查CUDA版本
nvcc --version

# 安装对应版本的PyTorch
# https://pytorch.org/get-started/locally/
```

#### 2. 内存不足
```python
# 设置TensorFlow内存增长
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
```

#### 3. 依赖冲突
```bash
# 创建虚拟环境
python -m venv kkbox_dl_env
source kkbox_dl_env/bin/activate  # Linux/Mac
kkbox_dl_env\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements_dl.txt
```

### 性能优化建议 / Performance Optimization

#### 1. 使用混合精度训练
```python
from tensorflow.keras.mixed_precision import experimental as mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_policy(policy)
```

#### 2. 启用XLA编译
```python
import tensorflow as tf
tf.config.optimizer.set_jit(True)
```

#### 3. 数据加载优化
```python
# 使用tf.data API进行高效数据加载
dataset = tf.data.Dataset.from_tensor_slices((features, labels))
dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
```

### 环境配置文件 / Environment Configuration Files

创建 `requirements_dl.txt`:
```
tensorflow==2.13.0
torch==2.0.1
torchvision==0.15.2
torchaudio==2.0.2
deepctr==0.9.0
recbole==1.1.1
lightgbm==4.0.0
xgboost==1.7.6
catboost==1.2
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.15.0
optuna==3.3.0
shap==0.42.1
```

### 安装命令汇总 / Installation Commands Summary

```bash
# 1. 创建虚拟环境
python -m venv kkbox_dl_env
kkbox_dl_env\Scripts\activate

# 2. 升级pip
python -m pip install --upgrade pip

# 3. 安装深度学习框架
pip install tensorflow==2.13.0 torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

# 4. 安装推荐系统库
pip install deepctr==0.9.0 recbole==1.1.1

# 5. 安装其他依赖
pip install -r requirements_dl.txt

# 6. 验证安装
python verify_environment.py
```

---

**注意**: 
- 确保有足够的磁盘空间（至少10GB）用于安装和模型训练
- GPU版本需要相应的CUDA和cuDNN支持
- 建议在虚拟环境中安装以避免依赖冲突