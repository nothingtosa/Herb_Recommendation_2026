param(
    [string]$Python = 'python',
    [string]$OutputRoot = 'result_models'
)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$modelRoot = [IO.Path]::GetFullPath((Join-Path $projectRoot $OutputRoot))
$modelStages = @(
    @{ Name='baseline'; Module='herbrec.experiments.baseline'; Extra=@() },
    @{ Name='optimized'; Module='herbrec.experiments.experiment'; Extra=@() },
    @{ Name='advanced'; Module='herbrec.experiments.advanced_experiment'; Extra=@('--reference-dir', (Join-Path $modelRoot 'optimized')) },
    @{ Name='oof'; Module='herbrec.experiments.oof_experiment'; Extra=@('--reference-dir', (Join-Path $modelRoot 'optimized')) }
)
# Fail before training if any stage would overwrite an existing result.
foreach ($modelStage in $modelStages) {
    $modelStagePath = Join-Path $modelRoot $modelStage.Name
    if ((Test-Path -LiteralPath $modelStagePath) -and (Get-ChildItem -LiteralPath $modelStagePath -Force | Select-Object -First 1)) {
        throw "Output is not empty: $modelStagePath. Choose a new -OutputRoot."
    }
}
$modelLogRoot = Join-Path $modelRoot 'logs'
New-Item -ItemType Directory -Path $modelLogRoot -Force | Out-Null
$modelFinalSubmission = Join-Path $projectRoot 'result_chapter/submission.csv'
$modelOriginalHash = (Get-FileHash -LiteralPath $modelFinalSubmission -Algorithm SHA256).Hash
$modelStatusPath = Join-Path $modelRoot 'rebuild_status.json'
$modelStatus = [ordered]@{ started=(Get-Date).ToString('o'); status='running'; output=$modelRoot; final_submission_sha256=$modelOriginalHash; stages=@() }
Push-Location -LiteralPath $projectRoot
try {
    foreach ($modelStage in $modelStages) {
        $modelStatus.current_stage = $modelStage.Name
        $modelStatus | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $modelStatusPath -Encoding UTF8
        $modelStageArgs = @('-B','-u','-m',$modelStage.Module,'--device','cuda','--output-dir',(Join-Path $modelRoot $modelStage.Name)) + $modelStage.Extra
        Write-Output ("Starting stage: " + $modelStage.Name)
        & $Python @modelStageArgs 2>&1 | Tee-Object -FilePath (Join-Path $modelLogRoot ($modelStage.Name + '.log'))
        if ($LASTEXITCODE -ne 0) { throw "Stage $($modelStage.Name) failed with exit code $LASTEXITCODE" }
        $modelStatus.stages += @{ name=$modelStage.Name; completed=(Get-Date).ToString('o') }
        $modelStatus | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $modelStatusPath -Encoding UTF8
    }
    if ((Get-FileHash -LiteralPath $modelFinalSubmission -Algorithm SHA256).Hash -ne $modelOriginalHash) { throw 'Original final submission changed unexpectedly.' }
    $modelStatus.status = 'training_completed'
    $modelStatus.completed = (Get-Date).ToString('o')
} catch {
    $modelStatus.status = 'failed'
    $modelStatus.error = $_.Exception.Message
    throw
} finally {
    $modelStatus | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $modelStatusPath -Encoding UTF8
    Pop-Location
}
