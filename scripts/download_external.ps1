# Public research data only. No project data is transmitted.
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$folder = Join-Path $projectRoot 'data/external/raw/tcm19'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
for ($offset = 0; $offset -lt 10000; $offset += 100) {
    $path = Join-Path $folder "rows_$offset.json"
    if (Test-Path -LiteralPath $path) { continue }
    $uri = "https://datasets-server.huggingface.co/rows?dataset=cduoduo%2FTCM_19W_DataSet-SFT&config=default&split=train&offset=$offset&length=100"
    $response = Invoke-WebRequest -Uri $uri -TimeoutSec 60 -MaximumRetryCount 2 -RetryIntervalSec 60
    $page = $response.Content | ConvertFrom-Json
    if ($page.rows.Count -ne 100 -or $page.rows[0].row_idx -ne $offset) { throw "Invalid page $offset" }
    [System.IO.File]::WriteAllText($path, $response.Content, [System.Text.UTF8Encoding]::new($false))
    Start-Sleep -Seconds 7
}
