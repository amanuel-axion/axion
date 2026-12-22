$ErrorActionPreference = "Stop"

$Repo = "amanuel-axion/axion"
$Asset = "axion-x86_64-pc-windows-msvc.zip"
$InstallDir = Join-Path $env:LOCALAPPDATA "axion\bin"
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("axion-install-" + [Guid]::NewGuid())

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

try {
    $ZipPath = Join-Path $TempDir $Asset
    $Url = "https://github.com/$Repo/releases/latest/download/$Asset"

    Write-Host "Downloading $Url ..."
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing

    Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($null -eq $UserPath) { $UserPath = "" }
    if ($UserPath -notlike "*$InstallDir*") {
        $NewPath = if ($UserPath.Trim() -eq "") { $InstallDir } else { "$UserPath;$InstallDir" }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added $InstallDir to your User PATH."
    }

    Write-Host "Installed axion to $InstallDir\axion.exe"
    Write-Host "Run: axion doctor"
} finally {
    Remove-Item -Recurse -Force -Path $TempDir -ErrorAction SilentlyContinue
}
