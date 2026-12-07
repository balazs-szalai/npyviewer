# Shared code for updating from / publishing to GitHub without git.
# Dot-sourced by launch.ps1 (update check) and publish.ps1 (upload).
#
# The repository is named in launcher\update.json: {"repo": "owner/name", "branch": "main"}.
# What this computer has installed is remembered in launcher\installed.json:
# the GitHub commit and the git blob hash of every file, so updates replace only
# changed files and never overwrite a file you edited yourself without a backup.
#
# Keep this file ASCII-only: Windows PowerShell 5.1 reads it as ANSI.

$GhConfigPath = Join-Path $Project "launcher\update.json"
$GhInstalledPath = Join-Path $Project "launcher\installed.json"
$GhPendingDir = Join-Path $Project "launcher\pending"
$GhUserAgent = "npyviewer-launcher"
$GhApi = if ($env:NPYVIEWER_GITHUB_API) { $env:NPYVIEWER_GITHUB_API } else { "https://api.github.com" }
$GhCodeload = if ($env:NPYVIEWER_GITHUB_CODELOAD) { $env:NPYVIEWER_GITHUB_CODELOAD } else { "https://codeload.github.com" }

# Folders / files that belong to this computer only - never published or replaced.
$GhExcludeTop = @(".venv", ".uv", ".git", "Claude outputs", "__pycache__")
$GhExcludeRel = @("launcher/installed.json", "launcher/pending", "launcher/backup")

function Use-Tls12 {
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor
            [Net.SecurityProtocolType]::Tls12
    } catch { }
}

function Get-GhConfig {
    if (-not (Test-Path -LiteralPath $GhConfigPath)) { return $null }
    try { $cfg = Get-Content -LiteralPath $GhConfigPath -Raw | ConvertFrom-Json } catch { return $null }
    if (-not $cfg.repo -or $cfg.repo -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') { return $null }
    if (-not $cfg.branch) { $cfg | Add-Member -NotePropertyName branch -NotePropertyValue "main" -Force }
    return $cfg
}

function Get-Installed {
    $empty = @{ commit = ""; files = @{} }
    if (-not (Test-Path -LiteralPath $GhInstalledPath)) { return $empty }
    try { $j = Get-Content -LiteralPath $GhInstalledPath -Raw | ConvertFrom-Json } catch { return $empty }
    $files = @{}
    if ($j.files) { foreach ($p in $j.files.PSObject.Properties) { $files[$p.Name] = [string]$p.Value } }
    return @{ commit = [string]$j.commit; files = $files }
}

function Save-Installed([string]$commit, [hashtable]$files) {
    $ordered = [ordered]@{}
    foreach ($k in ($files.Keys | Sort-Object)) { $ordered[$k] = $files[$k] }
    $json = [ordered]@{ commit = $commit; files = $ordered } | ConvertTo-Json -Depth 4
    [IO.File]::WriteAllText($GhInstalledPath, $json, (New-Object Text.UTF8Encoding($false)))
}

# git's hash of a file's content ("blob <size>\0<bytes>"), as GitHub reports it
function Get-BlobSha([string]$path) {
    $bytes = [IO.File]::ReadAllBytes($path)
    $header = [Text.Encoding]::ASCII.GetBytes("blob $($bytes.Length)" + [char]0)
    $sha = [Security.Cryptography.SHA1]::Create()
    try {
        [void]$sha.TransformBlock($header, 0, $header.Length, $null, 0)
        [void]$sha.TransformFinalBlock($bytes, 0, $bytes.Length)
        return (($sha.Hash | ForEach-Object { $_.ToString("x2") }) -join "")
    } finally { $sha.Dispose() }
}

function Test-GhExcluded([string]$rel) {
    $parts = $rel -split "/"
    if ($GhExcludeTop -contains $parts[0]) { return $true }
    if ($parts -contains "__pycache__") { return $true }
    foreach ($x in $GhExcludeRel) { if ($rel -eq $x -or $rel.StartsWith("$x/") -or $rel.StartsWith("$x-")) { return $true } }
    if ($rel -match '\.(pyc|log|old|npy|npz)$') { return $true }
    return $false
}

# Files of the program under $root: relative path (with /) -> full path
function Get-ProgramFiles([string]$root) {
    $result = @{}
    $rootFull = (Resolve-Path -LiteralPath $root).Path.TrimEnd("\", "/")
    foreach ($f in (Get-ChildItem -LiteralPath $rootFull -Recurse -File -Force -ErrorAction SilentlyContinue)) {
        $rel = $f.FullName.Substring($rootFull.Length + 1) -replace "\\", "/"
        if (-not (Test-GhExcluded $rel)) { $result[$rel] = $f.FullName }
    }
    return $result
}

function ConvertTo-LocalPath([string]$rel) {
    return (Join-Path $Project ($rel -replace "/", [IO.Path]::DirectorySeparatorChar))
}

# ------------------------------------------------------------------ update
# The newest commit on GitHub (40 hex characters), or $null (offline, ...)
function Get-LatestCommit($cfg, [int]$timeoutSec = 5) {
    Use-Tls12
    $uri = "$GhApi/repos/$($cfg.repo)/commits/$($cfg.branch)"
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri $uri -TimeoutSec $timeoutSec `
            -Headers @{ Accept = "application/vnd.github.sha"; "User-Agent" = $GhUserAgent }
    } catch { return $null }
    $c = $r.Content
    if ($c -is [byte[]]) { $c = [Text.Encoding]::ASCII.GetString($c) }
    $c = "$c".Trim()
    if ($c -match '^[0-9a-f]{40}$') { return $c }
    return $null
}

# Download a commit and leave it in launcher\pending (applied at the next start).
# Returns $true if a new version is waiting.
function Get-UpdateInBackground {
    $cfg = Get-GhConfig
    if (-not $cfg -or $env:NPYVIEWER_NO_UPDATE -or (Test-Path -LiteralPath (Join-Path $Project ".git"))) { return $false }
    $latest = Get-LatestCommit $cfg
    if (-not $latest) { return $false }
    if ((Get-Installed).commit -eq $latest) { return $false }
    $pendingInfo = Join-Path $GhPendingDir "pending.json"
    if (Test-Path -LiteralPath $pendingInfo) {
        try { if ((Get-Content -LiteralPath $pendingInfo -Raw | ConvertFrom-Json).commit -eq $latest) { return $true } } catch { }
    }
    $tmp = Join-Path $Project ("launcher\pending-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    $zip = "$tmp.zip"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$GhCodeload/$($cfg.repo)/zip/$latest" `
            -OutFile $zip -TimeoutSec 120 -Headers @{ "User-Agent" = $GhUserAgent }
        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
        $inner = @(Get-ChildItem -LiteralPath $tmp -Directory)
        if ($inner.Count -ne 1) { throw "unexpected archive layout" }
        $info = [ordered]@{ commit = $latest; folder = $inner[0].Name } | ConvertTo-Json
        [IO.File]::WriteAllText((Join-Path $tmp "pending.json"), $info, (New-Object Text.UTF8Encoding($false)))
        if (Test-Path -LiteralPath $GhPendingDir) { Remove-Item -LiteralPath $GhPendingDir -Recurse -Force }
        Rename-Item -LiteralPath $tmp -NewName "pending"
        return $true
    } catch {
        return $false
    } finally {
        Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# Install a version waiting in launcher\pending. Returns a short note, or $null.
function Install-PendingUpdate {
    $info = Join-Path $GhPendingDir "pending.json"
    if (-not (Test-Path -LiteralPath $info)) { return $null }
    # claim it (two launchers starting at once: only one installs)
    $claimed = Join-Path $Project ("launcher\pending-apply-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    try { Rename-Item -LiteralPath $GhPendingDir -NewName (Split-Path -Leaf $claimed) } catch { return $null }
    try {
        $meta = Get-Content -LiteralPath (Join-Path $claimed "pending.json") -Raw | ConvertFrom-Json
        $source = Join-Path $claimed $meta.folder
        $installed = Get-Installed
        $new = Get-ProgramFiles $source
        $backup = Join-Path $Project ("launcher\backup\" + (Get-Date -Format "yyyy-MM-dd_HHmmss"))
        $hashes = @{}
        foreach ($rel in $new.Keys) {
            $target = ConvertTo-LocalPath $rel
            $newSha = Get-BlobSha $new[$rel]
            $hashes[$rel] = $newSha
            if (Test-Path -LiteralPath $target) {
                $localSha = Get-BlobSha $target
                if ($localSha -eq $newSha) { continue }
                $known = $installed.files[$rel]
                if ($known -and $known -ne $localSha) {   # edited on this computer: keep a copy
                    $copy = Join-Path $backup ($rel -replace "/", [IO.Path]::DirectorySeparatorChar)
                    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $copy) | Out-Null
                    Copy-Item -LiteralPath $target -Destination $copy -Force
                }
            } else {
                New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
            }
            try {
                Copy-Item -LiteralPath $new[$rel] -Destination $target -Force
            } catch {
                # a running program (e.g. the launcher .exe) cannot be overwritten, but renamed
                $old = "$target.old"
                Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
                Rename-Item -LiteralPath $target -NewName (Split-Path -Leaf $old)
                Copy-Item -LiteralPath $new[$rel] -Destination $target -Force
            }
        }
        # files removed on GitHub: delete them here too, unless edited on this computer
        foreach ($rel in @($installed.files.Keys)) {
            if ($new.ContainsKey($rel)) { continue }
            $target = ConvertTo-LocalPath $rel
            if ((Test-Path -LiteralPath $target) -and (Get-BlobSha $target) -eq $installed.files[$rel]) {
                Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
            }
        }
        Save-Installed $meta.commit $hashes
        return "Updated to the newest version ($($meta.commit.Substring(0, 7)))."
    } finally {
        Remove-Item -LiteralPath $claimed -Recurse -Force -ErrorAction SilentlyContinue
    }
}
