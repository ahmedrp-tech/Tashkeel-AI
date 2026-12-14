[CmdletBinding()]
param([switch]$SkipLaunch)

$ErrorActionPreference = 'Stop'

function Invoke-Python {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE."
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            Invoke-Python -Executable py -Arguments @('-3.13', '-m', 'venv', '.venv')
        } else {
            Invoke-Python -Executable python -Arguments @('-m', 'venv', '.venv')
        }
    }
    Invoke-Python -Executable $venvPython -Arguments @('-c', 'import struct, sys; sys.exit(0 if sys.version_info[:2] == (3, 13) and struct.calcsize("P") == 8 else ''Use 64-bit Python 3.13 to create the .venv environment.'')')

    Write-Host 'Installing CUDA PyTorch and application dependencies...'
    Invoke-Python -Executable $venvPython -Arguments @('-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cu128', 'torch==2.11.0+cu128')
    Invoke-Python -Executable $venvPython -Arguments @('-m', 'pip', 'install', '-r', 'requirements-runtime.txt')
    Invoke-Python -Executable $venvPython -Arguments @('-m', 'pip', 'check')
    Invoke-Python -Executable $venvPython -Arguments @('-c', 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else ''CUDA is unavailable. Check that you have a compatible NVIDIA GPU and up-to-date driver.'')')

    $adapterPath = Join-Path $PSScriptRoot 'checkpoints\qwen-0.5b-main-5000\final_adapter'
    $adapterFiles = @('adapter_model.safetensors', 'adapter_config.json')
    $missingFiles = $adapterFiles | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $adapterPath $_) -PathType Leaf)
    }

    if ($missingFiles) {
        Write-Host 'Downloading the trained adapter...'
        $downloadPath = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('tashkeel-adapter-' + [guid]::NewGuid()))
        $archive = Join-Path $downloadPath.FullName 'final_adapter.zip'
        $extractedPath = Join-Path $downloadPath.FullName 'adapter'
        try {
            $releaseUrl = 'https://github.com/ahmedrp-tech/Tashkeel-AI/releases/download/v0.1.0/final_adapter.zip'
            Invoke-WebRequest -UseBasicParsing -Uri $releaseUrl -OutFile $archive
            $expectedHash = '985A002B6D986CF866A6FDC47A705752B3A51AFA6D3B39438150EC9644CFA8AF'
            if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
                throw 'The adapter archive checksum did not match the GitHub release.'
            }
            Expand-Archive -LiteralPath $archive -DestinationPath $extractedPath
            New-Item -ItemType Directory -Path $adapterPath -Force | Out-Null
            foreach ($file in $adapterFiles) {
                Copy-Item -LiteralPath (Join-Path $extractedPath $file) -Destination $adapterPath
            }
        } finally {
            $downloadedFiles = $adapterFiles | ForEach-Object { Join-Path $extractedPath $_ }
            foreach ($path in @($archive) + @($downloadedFiles) + @($extractedPath, $downloadPath.FullName)) {
                if (Test-Path -LiteralPath $path) {
                    Remove-Item -LiteralPath $path
                }
            }
        }
    }

    Write-Host 'Setup complete. The first inference may take longer while Qwen downloads and loads.'
    if (-not $SkipLaunch) {
        Invoke-Python -Executable $venvPython -Arguments @('-m', 'tashkeel_web.server')
    }
} finally {
    Pop-Location
}
