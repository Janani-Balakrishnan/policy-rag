<#
.SYNOPSIS
  Stop policy-rag on Docker Desktop's Kubernetes.

  Default: delete the workloads (API, Postgres, ingest Job, Services, ConfigMaps, PDB,
  NetworkPolicy) but KEEP the namespace, its Secrets and the Postgres PVC, so the next
  k8s-up.ps1 starts with the same data (and skips re-embedding unchanged PDFs).

  -Purge: delete the whole namespace, INCLUDING the database volume. Cannot be undone.
.EXAMPLE
  .\scripts\k8s-down.ps1
  .\scripts\k8s-down.ps1 -Purge
#>
param([switch]$Purge)
# "Continue", not "Stop": Windows PowerShell 5.1 turns every stderr line of a native program
# (docker's build progress, kubectl warnings) into an error, and "Stop" would abort on it.
# Failures are caught by checking $LASTEXITCODE instead, and `throw` always stops.
$ErrorActionPreference = "Continue"
$ns = "policy-rag"

$context = (kubectl config current-context).Trim()
if ($context -ne "docker-desktop") {
    throw "kubectl context is '$context', not 'docker-desktop'. Refusing."
}

if ($Purge) {
    Write-Host "Deleting namespace $ns, including the database volume (data-postgres-0)."
    kubectl delete namespace $ns --ignore-not-found --wait=true
} else {
    kubectl delete -n $ns --ignore-not-found `
        deployment/rag-api statefulset/postgres job/ingest service/rag-api service/postgres `
        pdb/rag-api networkpolicy/postgres-allow-app-only configmap/postgres-init
    # The settings ConfigMaps are named rag-config-<hash> (one per settings version).
    $configs = kubectl get configmap -n $ns -o name | Where-Object { $_ -like "configmap/rag-config-*" }
    if ($configs) { kubectl delete -n $ns $configs }   # one name or several; NOT @configs (splatting splits a single string)
    Write-Host "Kept: namespace $ns, its Secrets and the Postgres PVC:"
    kubectl get pvc,secret -n $ns
}
if ($LASTEXITCODE -ne 0) { throw "kubectl failed (exit code $LASTEXITCODE)" }
