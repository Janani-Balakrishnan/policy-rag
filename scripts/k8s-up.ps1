<#
.SYNOPSIS
  Build the image and run policy-rag on Docker Desktop's Kubernetes, then ingest the demo PDFs.

  1. refuse to run unless kubectl points at docker-desktop
  2. build policy-rag-api:<tag>   (tag = newTag in k8s/kustomization.yaml)
  3. Secrets from .env            (scripts/k8s-secrets.ps1; never prints values)
  4. kubectl apply -k k8s/        and wait for Postgres and the API
  5. ingest Job                   (delete the old one, create a new one, wait, show its report)
.EXAMPLE
  .\scripts\k8s-up.ps1
  .\scripts\k8s-up.ps1 -SkipBuild -SkipIngest
#>
param([switch]$SkipBuild, [switch]$SkipIngest)
# "Continue", not "Stop": Windows PowerShell 5.1 turns every stderr line of a native program
# (docker's build progress, kubectl warnings) into an error, and "Stop" would abort on it.
# Failures are caught by checking $LASTEXITCODE instead, and `throw` always stops.
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
$ns = "policy-rag"

function Assert-Ok([string]$what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

function Get-Tag([string]$kustomization) {
    $m = Select-String -LiteralPath $kustomization -Pattern 'newTag:\s*"?([^"\s]+)"?'
    if (-not $m) { throw "no newTag in $kustomization" }
    return $m.Matches[0].Groups[1].Value
}

$context = (kubectl config current-context).Trim()
if ($context -ne "docker-desktop") {
    throw "kubectl context is '$context', not 'docker-desktop'. Refusing to deploy."
}

$tag = Get-Tag (Join-Path $root "k8s\kustomization.yaml")
$jobTag = Get-Tag (Join-Path $root "k8s\ingest\kustomization.yaml")
if ($tag -ne $jobTag) { throw "image tags differ: k8s/ ($tag) vs k8s/ingest/ ($jobTag)" }

if (-not $SkipBuild) {
    Write-Host "== build policy-rag-api:$tag"
    docker build -t "policy-rag-api:$tag" $root; Assert-Ok "docker build"
}

Write-Host "== secrets"
& (Join-Path $PSScriptRoot "k8s-secrets.ps1")

Write-Host "== apply k8s/"
kubectl apply -k (Join-Path $root "k8s"); Assert-Ok "kubectl apply"
kubectl rollout status statefulset/postgres -n $ns --timeout=180s; Assert-Ok "postgres rollout"
kubectl rollout status deployment/rag-api -n $ns --timeout=300s; Assert-Ok "rag-api rollout"

if (-not $SkipIngest) {
    Write-Host "== ingest Job"
    kubectl delete job ingest -n $ns --ignore-not-found; Assert-Ok "delete old job"
    kubectl apply -k (Join-Path $root "k8s\ingest"); Assert-Ok "apply job"
    kubectl wait --for=condition=complete job/ingest -n $ns --timeout=600s
    $waited = $LASTEXITCODE
    kubectl logs job/ingest -n $ns --tail=20
    if ($waited -ne 0) { throw "ingest Job did not complete" }
}

kubectl get pods -n $ns
Write-Host ""
Write-Host "Ready. To reach the API on http://127.0.0.1:8001 run (and keep it open):"
Write-Host "  kubectl port-forward -n $ns svc/rag-api 8001:80"
