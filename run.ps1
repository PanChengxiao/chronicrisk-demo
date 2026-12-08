# 本机快捷入口（Windows PowerShell）
# 用法：.\run.ps1 train | .\run.ps1 app | .\run.ps1 test | .\run.ps1 data
param([Parameter(Position = 0)][string]$cmd = "train")

$root = $PSScriptRoot
# 优先使用项目内已装好的依赖（.deps），没有就靠你自己 pip install 的环境
if (Test-Path (Join-Path $root ".deps")) {
    $env:PYTHONPATH = Join-Path $root ".deps"
}
$env:PYTHONIOENCODING = "utf-8"
$py = (Get-Command python).Source

Push-Location $root
try {
    switch ($cmd) {
        "data"    { & $py "scripts/fetch_data.py" }
        "train"   { & $py -m src.models.train }
        "test"    { & $py "tests/smoke_test.py" }
        "app"     { & $py -m streamlit run "streamlit_app.py" }
        "console" { & $py -m streamlit run "app/streamlit_app.py" }
        default   { Write-Host "用法: .\run.ps1 [data|train|test|app|console]" }
    }
}
finally { Pop-Location }
