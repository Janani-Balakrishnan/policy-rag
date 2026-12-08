<#
.SYNOPSIS
  Create or update the policy-rag Secrets on the cluster from .env. Never prints a value.

  Reads ONLY these keys from .env:
    GEMINI_API_KEY, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB   (required)
    LANGSMITH_API_KEY                                               (optional: tracing)
  and makes two Secrets in the namespace:
    postgres-credentials  user, password, db           (for the Postgres pod)
    rag-secrets           gemini-api-key, database-url, langsmith-api-key (API + ingest Job)

  How values travel: each one is written to its own file in a new folder under the user's
  temp folder, and kubectl reads it with --from-file. So no value is ever on a command line
  (visible in the process list) or in the console. The folder is deleted in `finally`, also
  when something fails. "create --dry-run=client -o yaml | kubectl apply" creates the Secret
  the first time and updates it after that.

  Before anything is shown, kubectl's output is checked for every value (and its base64
  form, the encoding Secrets use). If one is found, the output is withheld and the script
  fails.
.EXAMPLE
  .\scripts\k8s-secrets.ps1
#>
param(
    [string]$EnvFile = (Join-Path $PSScriptRoot "..\.env"),
    [string]$Namespace = "policy-rag"
)
# "Continue", not "Stop": Windows PowerShell 5.1 turns every stderr line of a native program
# (docker's build progress, kubectl warnings) into an error, and "Stop" would abort on it.
# Failures are caught by checking $LASTEXITCODE instead, and `throw` always stops.
$ErrorActionPreference = "Continue"

function Read-DotEnv([string]$path) {
    if (-not (Test-Path $path)) { throw "Not found: $path" }
    $pairs = @{}
    foreach ($line in Get-Content -LiteralPath $path) {
        $t = $line.Trim()
        if ($t -eq "" -or $t.StartsWith("#") -or -not $t.Contains("=")) { continue }
        $i = $t.IndexOf("=")
        $pairs[$t.Substring(0, $i).Trim()] = $t.Substring($i + 1).Trim()
    }
    return $pairs
}

function Invoke-Checked([scriptblock]$command, [string[]]$secretValues) {
    # Run a kubectl pipeline, keep its output, and show it only if no secret is in it.
    $output = (& $command 2>&1 | Out-String)
    $failed = $LASTEXITCODE -ne 0
    foreach ($v in $secretValues) {
        $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($v))
        if ($output.Contains($v) -or $output.Contains($b64)) {
            throw "kubectl output contained a secret value; output withheld."
        }
    }
    Write-Host $output.TrimEnd()
    if ($failed) { throw "kubectl failed (exit code $LASTEXITCODE)" }
}

$envValues = Read-DotEnv $EnvFile
foreach ($key in "GEMINI_API_KEY", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB") {
    if (-not $envValues[$key]) { throw "$key is missing or empty in $EnvFile" }
}
$user = $envValues["POSTGRES_USER"]
$password = $envValues["POSTGRES_PASSWORD"]
$dbName = $envValues["POSTGRES_DB"]
# URL-encode user and password: a character like @ or / in the password would break the URL.
$databaseUrl = "postgresql+asyncpg://{0}:{1}@postgres:5432/{2}" -f `
    [Uri]::EscapeDataString($user), [Uri]::EscapeDataString($password), $dbName

$secrets = [ordered]@{
    "postgres-credentials" = [ordered]@{ "user" = $user; "password" = $password; "db" = $dbName }
    "rag-secrets"          = [ordered]@{ "gemini-api-key" = $envValues["GEMINI_API_KEY"];
                                         "database-url"   = $databaseUrl }
}
if ($envValues["LANGSMITH_API_KEY"]) {
    $secrets["rag-secrets"]["langsmith-api-key"] = $envValues["LANGSMITH_API_KEY"]
}
# What must never appear in the output. The user and database names are left out: they
# are not secret, and short names could match ordinary words in kubectl's messages.
$mustNotAppear = @($password, $databaseUrl, $envValues["GEMINI_API_KEY"])
if ($envValues["LANGSMITH_API_KEY"]) { $mustNotAppear += $envValues["LANGSMITH_API_KEY"] }

$tempDir = Join-Path ([IO.Path]::GetTempPath()) ("k8s-secrets-" + [Guid]::NewGuid().ToString("N"))
try {
    New-Item -ItemType Directory -Path $tempDir -ErrorAction Stop | Out-Null
    Invoke-Checked {
        kubectl create namespace $Namespace --dry-run=client -o yaml | kubectl apply -f -
    } $mustNotAppear

    foreach ($name in $secrets.Keys) {
        $fromFiles = @()
        foreach ($key in $secrets[$name].Keys) {
            $file = Join-Path $tempDir "$name.$key"
            # No newline at the end, no BOM: the file's bytes are exactly the value.
            [IO.File]::WriteAllText($file, $secrets[$name][$key], (New-Object Text.UTF8Encoding $false))
            $fromFiles += "--from-file=$key=$file"
        }
        Invoke-Checked {
            kubectl create secret generic $name -n $Namespace @fromFiles --dry-run=client -o yaml |
                kubectl apply -f -
        } $mustNotAppear
    }
}
finally {
    if (Test-Path $tempDir) { Remove-Item -LiteralPath $tempDir -Recurse -Force }
}
