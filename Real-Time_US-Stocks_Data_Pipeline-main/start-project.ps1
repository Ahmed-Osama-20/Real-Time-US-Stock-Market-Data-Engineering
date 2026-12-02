$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path (Join-Path $ProjectRoot "docker-compose.yml"))) {
    throw "docker-compose.yml was not found in $ProjectRoot"
}

docker compose -f (Join-Path $ProjectRoot "docker-compose.yml") config --quiet
docker compose -f (Join-Path $ProjectRoot "docker-compose.yml") up -d
