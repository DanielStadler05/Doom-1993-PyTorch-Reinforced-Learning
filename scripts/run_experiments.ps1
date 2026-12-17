# Reproduces the experiments reported in README.md on Windows (PowerShell).
# Assumes the virtual environment from README.md section 5.1 exists at .venv.
#
# Usage (from the project root):
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1
#
# The script runs three seeds per reward condition side by side. Each training
# uses 2 worker environments; --cpu-offset 0/5/10 gives every run a disjoint
# set of CPU cores (5 cores per run -> 15 of 16 logical CPUs used).

$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Virtual environment not found at $py. Follow README section 5.1 first." }
Set-Location (Join-Path $PSScriptRoot "..")

function Start-TrainingBatch {
    param([string]$Config, [string]$Prefix, [int]$Timesteps = 200000)
    Write-Host "=== Training $Prefix (3 seeds x $Timesteps steps) ==="
    $procs = @()
    for ($i = 0; $i -lt 3; $i++) {
        $seed = $i + 1
        $offset = $i * 5
        $run = "${Prefix}_s${seed}"
        $log = "results/${run}.log"
        $argList = @(
            "train.py", "--config", $Config, "--run-name", $run,
            "--seed", "$seed", "--timesteps", "$Timesteps", "--cpu-offset", "$offset", "--overwrite"
        )
        $procs += Start-Process -FilePath $py -ArgumentList $argList -PassThru -NoNewWindow `
            -RedirectStandardOutput $log -RedirectStandardError "results/${run}.err.log"
    }
    $procs | Wait-Process
    Write-Host "=== Finished $Prefix ==="
}

New-Item -ItemType Directory -Force -Path "results", "results/eval", "results/plots", "results/videos" | Out-Null

# --- 1) Train shaped (custom reward) and native (baseline) agents -----------
Start-TrainingBatch -Config "configs/defend_the_center_shaped.yaml" -Prefix "dtc_shaped" -Timesteps 200000
Start-TrainingBatch -Config "configs/defend_the_center_native.yaml" -Prefix "dtc_native" -Timesteps 200000

# --- 2) Final evaluation (30 deterministic episodes, shared seeds) -----------
foreach ($prefix in @("dtc_shaped", "dtc_native")) {
    foreach ($seed in 1..3) {
        $run = "${prefix}_s${seed}"
        & $py evaluate.py --model "results/runs/$run/final_model.zip" --episodes 30 `
            --out "results/eval/${run}.json"
    }
}
& $py evaluate.py --random --config configs/defend_the_center_shaped.yaml --episodes 100 `
    --out results/eval/random.json

# --- 3) Demo videos -----------------------------------------------------------
& $py evaluate.py --model results/runs/dtc_shaped_s1/final_model.zip --episodes 30 `
    --video results/videos/dtc_shaped_s1_agent.mp4 --video-episodes 2
& $py evaluate.py --model results/runs/dtc_native_s2/final_model.zip --episodes 30 `
    --video results/videos/dtc_native_s2_agent.mp4 --video-episodes 1 --out results/eval/dtc_native_s2.json

# --- 4) Summary table ---------------------------------------------------------
& $py scripts/summarize_eval.py `
    --groups "PPO, anpassad belöning=results/eval/dtc_shaped_s1.json,results/eval/dtc_shaped_s2.json,results/eval/dtc_shaped_s3.json" `
             "PPO, native belöning=results/eval/dtc_native_s1.json,results/eval/dtc_native_s2.json,results/eval/dtc_native_s3.json" `
             "Slumpmässig policy=results/eval/random.json" `
    --out results/eval/summary_table.json --md-out results/eval/summary_table.md

# --- 5) Plots -----------------------------------------------------------------
& $py plot_results.py learning `
    --conditions "Custom reward=dtc_shaped_s1,dtc_shaped_s2,dtc_shaped_s3" `
                 "Native reward=dtc_native_s1,dtc_native_s2,dtc_native_s3" `
    --title "PPO on ViZDoom: custom reward shaping vs native reward" `
    --out results/plots/learning_curves.png

& $py plot_results.py eval `
    --entries "PPO custom reward=results/eval/dtc_shaped_s1.json,results/eval/dtc_shaped_s2.json,results/eval/dtc_shaped_s3.json" `
              "PPO native reward=results/eval/dtc_native_s1.json,results/eval/dtc_native_s2.json,results/eval/dtc_native_s3.json" `
              "Random policy=results/eval/random.json" `
    --title "Final evaluation: custom reward vs native reward vs random policy" `
    --subtitle "Deterministic evaluation: 30 episodes per trained model (90 pooled per reward), 100 for the random policy; mean values" `
    --out results/plots/eval_comparison.png

Write-Host "All experiments finished."
