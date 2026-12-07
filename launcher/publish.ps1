# Publish this folder's program files to GitHub as one new version - no git needed.
#
# Start it with publish.bat. It compares the files here with the newest version
# on GitHub, shows what changed, asks for a short description and uploads only
# the changed files (GitHub's REST API). Other computers get the new version at
# their next start (launch.ps1 / github.ps1).
#
# It needs a GitHub access token with write access to the repository, asked for
# once and stored encrypted for your Windows user only in
#     %APPDATA%\npyviewer\github-token.txt
# (delete that file to enter a new token).
#
# Keep this file ASCII-only: Windows PowerShell 5.1 reads it as ANSI.

param([string]$Message = "", [switch]$Yes)

$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "github.ps1")
$Api = $GhApi

function Fail([string]$text) {
    Write-Host ""
    Write-Host $text -ForegroundColor Red
    exit 1
}

function Get-TokenFile {
    $dir = if ($env:APPDATA) { Join-Path $env:APPDATA "npyviewer" } else { Join-Path $HOME ".npyviewer" }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    return (Join-Path $dir "github-token.txt")
}

function Get-Token($cfg) {
    if ($env:NPYVIEWER_GITHUB_TOKEN) { return $env:NPYVIEWER_GITHUB_TOKEN }
    $file = Get-TokenFile
    if (Test-Path -LiteralPath $file) {
        try {
            $secure = Get-Content -LiteralPath $file -Raw | ConvertTo-SecureString
            return [Runtime.InteropServices.Marshal]::PtrToStringBSTR(
                [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
        } catch {
            Write-Host "The saved token could not be read; please enter it again."
        }
    }
    Write-Host ""
    Write-Host "A GitHub access token is needed once (it is stored encrypted for your Windows user)."
    Write-Host "Create one at  https://github.com/settings/personal-access-tokens/new"
    Write-Host "  - Repository access: Only select repositories -> $($cfg.repo)"
    Write-Host "  - Permissions: Contents -> Read and write"
    Write-Host ""
    $secure = Read-Host "Paste the token here (it is not shown)" -AsSecureString
    $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR(
        [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
    if (-not $token.Trim()) { Fail "No token entered." }
    try { $secure | ConvertFrom-SecureString | Set-Content -LiteralPath $file } catch { }
    return $token.Trim()
}

function Invoke-Gh([string]$method, [string]$path, $body = $null) {
    $headers = @{
        Authorization = "Bearer $script:Token"
        Accept = "application/vnd.github+json"
        "X-GitHub-Api-Version" = "2022-11-28"
        "User-Agent" = $GhUserAgent
    }
    $params = @{ Method = $method; Uri = "$Api$path"; Headers = $headers; UseBasicParsing = $true; TimeoutSec = 120 }
    if ($null -ne $body) {
        $params.Body = [Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 6 -Compress))
        $params.ContentType = "application/json; charset=utf-8"
    }
    try {
        return Invoke-RestMethod @params
    } catch {
        $status = $null
        try { $status = [int]$_.Exception.Response.StatusCode } catch { }
        $err = New-Object Exception("GitHub answered $status for $method $path : $($_.Exception.Message)")
        $err.Data["status"] = $status
        throw $err
    }
}

# ------------------------------------------------------------------ main
Use-Tls12
$cfg = Get-GhConfig
if (-not $cfg) { Fail "launcher\update.json does not name a repository (`"repo`": `"owner/name`")." }
Write-Host "Publishing NPY Viewer to github.com/$($cfg.repo) (branch $($cfg.branch))"
$script:Token = Get-Token $cfg

# the newest version on GitHub
$parent = $null
$remote = @{}
try {
    $ref = Invoke-Gh GET "/repos/$($cfg.repo)/git/ref/heads/$($cfg.branch)"
    $parent = $ref.object.sha
    $commit = Invoke-Gh GET "/repos/$($cfg.repo)/git/commits/$parent"
    $tree = Invoke-Gh GET "/repos/$($cfg.repo)/git/trees/$($commit.tree.sha)?recursive=1"
    foreach ($e in $tree.tree) { if ($e.type -eq "blob") { $remote[$e.path] = $e.sha } }
} catch {
    $status = $_.Exception.Data["status"]
    if ($status -eq 401 -or $status -eq 403) {
        Remove-Item -LiteralPath (Get-TokenFile) -Force -ErrorAction SilentlyContinue
        Fail "GitHub refused the token ($status). It was forgotten - run publish.bat again and enter a valid one."
    }
    if ($status -ne 404 -and $status -ne 409) { Fail $_.Exception.Message }
    # an empty repository: create a first commit so the API can work with it
    Write-Host "The repository is empty - creating the first commit..."
    $readme = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $Project "README.md")))
    $r = Invoke-Gh PUT "/repos/$($cfg.repo)/contents/README.md" @{ message = "Start"; content = $readme; branch = $cfg.branch }
    $parent = $r.commit.sha
    $remote["README.md"] = $r.content.sha
}

$installed = Get-Installed
if ($installed.commit -and $installed.commit -ne $parent -and -not $Yes) {
    Write-Host ""
    Write-Host "GitHub has a version this computer has not installed yet (published from elsewhere?)." -ForegroundColor Yellow
    Write-Host "Publishing now replaces it with the files here. Start NPY Viewer twice first to get it."
    if ((Read-Host "Publish anyway? [y/N]") -notmatch '^[yY]') { exit 1 }
}

# compare
$local = Get-ProgramFiles $Project
$hashes = @{}
$changed = New-Object System.Collections.Generic.List[string]
foreach ($rel in ($local.Keys | Sort-Object)) {
    $hashes[$rel] = Get-BlobSha $local[$rel]
    if ($remote[$rel] -ne $hashes[$rel]) { $changed.Add($rel) }
}
$removed = @($remote.Keys | Where-Object { -not $local.ContainsKey($_) } | Sort-Object)
if ($changed.Count -eq 0 -and $removed.Count -eq 0) {
    Save-Installed $parent $hashes
    Write-Host "Nothing to publish - GitHub already has exactly these files." -ForegroundColor Green
    exit 0
}
Write-Host ""
foreach ($rel in $changed) { Write-Host ("  " + $(if ($remote.ContainsKey($rel)) { "changed " } else { "new     " }) + $rel) }
foreach ($rel in $removed) { Write-Host "  removed $rel" }
Write-Host ""
if (-not $Message) {
    if ($Yes) { $Message = "Update" }
    else {
        $Message = Read-Host "Describe the change in a few words (Enter = 'Update', Ctrl+C = cancel)"
        if (-not $Message.Trim()) { $Message = "Update" }
    }
}

# upload changed files, then one tree + commit for the whole folder
$entries = New-Object System.Collections.Generic.List[object]
$k = 0
foreach ($rel in ($local.Keys | Sort-Object)) {
    if ($changed.Contains($rel)) {
        $k++
        Write-Host "  uploading ($k/$($changed.Count)) $rel"
        $content = [Convert]::ToBase64String([IO.File]::ReadAllBytes($local[$rel]))
        $blob = Invoke-Gh POST "/repos/$($cfg.repo)/git/blobs" @{ content = $content; encoding = "base64" }
        if ($blob.sha -ne $hashes[$rel]) { Fail "Upload of $rel gave an unexpected hash." }
    }
    $entries.Add(@{ path = $rel; mode = "100644"; type = "blob"; sha = $hashes[$rel] })
}
$newTree = Invoke-Gh POST "/repos/$($cfg.repo)/git/trees" @{ tree = $entries.ToArray() }
$newCommit = Invoke-Gh POST "/repos/$($cfg.repo)/git/commits" @{ message = $Message; tree = $newTree.sha; parents = @($parent) }
try {
    [void](Invoke-Gh PATCH "/repos/$($cfg.repo)/git/refs/heads/$($cfg.branch)" @{ sha = $newCommit.sha })
} catch {
    Fail "GitHub changed meanwhile (published from elsewhere?) - nothing was replaced. Run publish.bat again."
}
Save-Installed $newCommit.sha $hashes
Write-Host ""
Write-Host "Published: $($newCommit.sha.Substring(0, 7))  `"$Message`"" -ForegroundColor Green
Write-Host "Other computers install it at their next start of NPY Viewer."
