# How to run (Windows, PowerShell 7)

## Setup

```powershell
git clone https://github.com/i-am-somasai/16BITALU.git code
git -C code checkout 6e431f3448c6ecb3f5df3d780ed75f9163302f3e
mkdir code\ml\models_shipped_not_loaded
move code\ml\models\*.joblib code\ml\models_shipped_not_loaded
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The downloaded `.joblib` model files are moved aside and never loaded, because
loading such a file from an unknown source can run code. Training creates new ones.

## Run

Use PowerShell 7 (`pwsh`) and keep the same window open for all three scripts.

```powershell
cd "E:\JB\VILNIUS\Intelligent systems\HW1-ppa-ml\code"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:MPLBACKEND = "Agg"
$env:OPENBLAS_NUM_THREADS = "1"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$py = "..\.venv\Scripts\python.exe"
& $py ml\prepare_data.py 2>&1 | Tee-Object ..\logs\1_prepare.log
& $py ml\train.py --seeds 3 2>&1 | Tee-Object ..\logs\2_train.log
& $py ml\evaluate.py 2>&1 | Tee-Object ..\logs\3_evaluate.log
```

| Setting | Purpose |
|---|---|
| `PYTHONUTF8` | Read and print text as UTF-8 |
| `PYTHONUNBUFFERED` | Show progress while the script runs |
| `MPLBACKEND=Agg` | Save plots to files without opening windows |
| `OPENBLAS_NUM_THREADS` | The author reports high CPU use without it (`train.py` also sets it itself) |

## Test on different data

In the same window, still inside `code`:

```powershell
& $py ..\extra_data\run_other_data.py 2>&1 | Tee-Object ..\logs\4_other_data.log
```
