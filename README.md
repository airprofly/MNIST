**Project Overview**

这是一个用于训练与测试 MNIST 手写数字识别模型的轻量级示例仓库，包含数据加载、模型定义、训练与测试脚本。

**Repository Structure**
- **main**: Entrypoint, parse args and dispatch to train/test. See [main.py](main.py)
- **train**: Training routine. See [train.py](train.py)
- **test**: Testing / evaluation routine. See [test.py](test.py)
- **model**: Model definition. See [model.py](model.py)
- **utils**: Helpers: data loader and argument parser. See [utils/loadData.py](utils/loadData.py) and [utils/paser.py](utils/paser.py)
- **data/MNIST/raw**: Place the MNIST raw files here (see Data Preparation)

**Dependencies**
- **Python**: 3.8+ recommended
- **PyTorch / torchvision**: install matching your CUDA or CPU build. Example (CPU):

```bash
pip install torch torchvision
```

**Data Preparation (重要 — 不使用 download=True)**
- 本仓库的 `utils/loadData.py` 使用 `download=False`，因此请准备好本地 MNIST 数据文件并放到 `data/MNIST/raw` 下。
- 从官方网站或已有存档取得以下四个文件（通常后缀为 `.gz`）：
	- `train-images-idx3-ubyte.gz`
	- `train-labels-idx1-ubyte.gz`
	- `t10k-images-idx3-ubyte.gz`
	- `t10k-labels-idx1-ubyte.gz`
- 将文件放到仓库的 `data/MNIST/raw/`：

```bash
# 在仓库根目录下执行（示例）
mkdir -p data/MNIST/raw
# 将四个 .gz 文件复制或移动到 data/MNIST/raw/
mv /path/to/*.gz data/MNIST/raw/
```

- 解压（必须生成未压缩的 idx 文件，`torchvision` 在 `download=False` 时会寻找这些原始文件）：

```bash
gunzip -k data/MNIST/raw/*.gz
# 或者：gzip -d data/MNIST/raw/*.gz
```

确认 `data/MNIST/raw` 中存在未压缩的文件，例如 `train-images-idx3-ubyte`。

**Run (示例)**
- 训练：

```bash
python main.py --mode train --data_dir ./data
```

- 测试（使用已保存的模型）：

```bash
python main.py --mode test --data_dir ./data --save_model_path ./mnist_model.pth
```

**Command-line Arguments**
- **batch_size**: Input batch size for training (default: 64).
- **test_batch_size**: Input batch size for testing (default: 1000).
- **epochs**: Number of epochs to train (default: 10).
- **lr**: Learning rate (default: 0.01).
- **momentum**: SGD momentum (default: 0.9).
- **no_cuda**: Add `--no_cuda` to disable CUDA.
- **data_dir**: Directory for data (default: `./data`).
- **save_model_path**: Where to save/load model (default: `./mnist_model.pth`).
- **mode**: `train` or `test` (default: `train`).

**Troubleshooting**
- 错误 `Dataset not found. You can use download=True to download it`：说明 `torchvision` 在 `download=False` 下未找到原始 idx 文件。解决方法：
	- 检查 `data/MNIST/raw` 是否存在且包含未压缩的 `*-images-idx3-ubyte` 和 `*-labels-idx1-ubyte` 文件；
	- 如果只有 `.gz`，请解压（见上）；
	- 确保 `data_dir` 参数传入正确的路径（默认 `./data`）。

**Notes**
- 代码中的参数解析在 [utils/paser.py](utils/paser.py)。
- 数据加载逻辑在 [utils/loadData.py](utils/loadData.py)，默认使用 `download=False`，所以必须预先准备本地数据。

