param([switch]$Bootstrap, [string]$Clang = $env:BLOOD_CC, [switch]$Test)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if ($Bootstrap) {
    New-Item -ItemType Directory -Force .tools\windows | Out-Null
    $archive = '.tools\blood-win.zip'
    if (!(Test-Path $archive)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/anomalyco/blood/releases/download/v0.0.28/blood-0.0.28-windows-x86_64.zip' -OutFile $archive
    }
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne '096ab95093b94792736121437f43f5eed7a240d14030196c126db79dd1f6aa0b') {
        throw 'Blood archive digest mismatch'
    }
    Expand-Archive -Path $archive -DestinationPath .tools\windows -Force
}
$before = $env:BLOOD_CC
try {
    if ($Clang) { $env:BLOOD_CC = $Clang }
    & .\scripts\windows.cmd
    if ($LASTEXITCODE) { throw 'Blood compilation failed' }
} finally {
    $env:BLOOD_CC = $before
}
if ($Test) {
    $out = "runs\win-$([guid]::NewGuid().ToString('N'))"
    function Invoke-SynapseCheck {
        & .\build\synapse.exe @args
        if ($LASTEXITCODE) { throw "Nonzero exit $LASTEXITCODE" }
    }
    Invoke-SynapseCheck doctor --profile local-cpu
    foreach ($model in 'tiny-gpt-cpu','tiny-qwen-lora-cpu') {
        Invoke-SynapseCheck train --profile $model --steps 4 --trace --out "$out\$model\full"
        Invoke-SynapseCheck train --profile $model --steps 2 --out "$out\$model\first"
        Invoke-SynapseCheck resume --from "$out\$model\first\latest" --additional-steps 2 --out "$out\$model\last"
        $full = (Get-FileHash "$out\$model\full\state.safetensors").Hash
        $last = (Get-FileHash "$out\$model\last\state.safetensors").Hash
        if ($full -ne $last) { throw 'Restart mismatch' }
        Invoke-SynapseCheck generate --from "$out\$model\last\latest" --greedy --prompt 'int tick'
        Write-Output "PASS $model $full"
    }
    Write-Output "Evidence $out"
}
