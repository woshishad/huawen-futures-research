# research_v51：连续反向与持仓状态退出

运行顺序：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python test51.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python run51.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python audit51.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python report51.py
```

`execution51.py`使用连续反向预测和当前清算状态，`reference51.py`独立按时间事件回放；`test51.py`覆盖单次反向、恢复、断点、状态中性、回吐和硬止损。所有参数仅在18、22训练期选择，最终模型沿用v49五日冻结模型。
