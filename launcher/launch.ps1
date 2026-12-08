# NPY Viewer launcher (started hidden by npyviewer.vbs).
#
#  1. finds uv - on the PATH, in the usual install folders, or in .uv\ of this
#     project; if there is none it offers to install it into .uv\ (official
#     installer from astral.sh, no admin rights, PATH is not changed)
#  2. runs "uv sync" so Python and all packages are there and up to date
#  3. starts the viewer with the given files
#  4. afterwards (the viewer is already open) asks GitHub whether there is a
#     newer version; if so, it is downloaded and installed at the next start
#     (see github.ps1; repository in update.json, NPYVIEWER_NO_UPDATE=1 turns it off)
#
# A small startup window appears when a step takes longer than a moment
# (downloading packages, the first start, ...) and shows what is happening.
# Errors are shown in a message box. Arguments: files / folders to open.
# Exit codes: 0 = viewer started, 2 = a message was shown to the user.
#
# Keep this file ASCII-only: Windows PowerShell 5.1 reads it as ANSI.

$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
$IconPath = Join-Path $Project "src\npyviewer\resources\npyviewer.ico"
$LocalUvDir = Join-Path $Project ".uv"
$ShowAfterMs = 250
$Files = @($args)

# ----------------------------------------------------------------- helpers
function Quote([string]$s) {
    # quote one command line argument (CreateProcess rules)
    if ($s -eq "") { return '""' }
    if ($s -notmatch '[\s"]') { return $s }
    $s = $s -replace '(\\*)"', '$1$1\"'      # backslashes before a quote are doubled
    $s = $s -replace '(\\+)$', '$1$1'        # ... and at the end (before our closing quote)
    return '"' + $s + '"'
}

$script:Forms = $false
function Use-Forms {
    if (-not $script:Forms) {
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing
        [System.Windows.Forms.Application]::EnableVisualStyles()
        $script:Forms = $true
    }
}

function Show-Message([string]$text, [string]$icon = "Error") {
    Use-Forms
    Close-Splash
    [void][System.Windows.Forms.MessageBox]::Show($text, "NPY Viewer", "OK", $icon)
}

# ------------------------------------------------------------ startup window
$script:Splash = $null
$script:Status = $null

function Show-Splash {
    if ($script:Splash) { return }
    Use-Forms
    $f = New-Object System.Windows.Forms.Form
    $f.FormBorderStyle = "None"
    $f.StartPosition = "CenterScreen"
    $f.Size = New-Object System.Drawing.Size(460, 150)
    $f.BackColor = [System.Drawing.Color]::FromArgb(205, 210, 220)   # thin frame
    $f.ShowInTaskbar = $true
    $f.Text = "NPY Viewer"
    if (Test-Path $IconPath) { $f.Icon = New-Object System.Drawing.Icon($IconPath) }

    $panel = New-Object System.Windows.Forms.Panel
    $panel.BackColor = [System.Drawing.Color]::White
    $panel.Location = New-Object System.Drawing.Point(1, 1)
    $panel.Size = New-Object System.Drawing.Size(458, 148)
    $f.Controls.Add($panel)

    if (Test-Path $IconPath) {
        $pic = New-Object System.Windows.Forms.PictureBox
        $pic.Image = (New-Object System.Drawing.Icon($IconPath, 64, 64)).ToBitmap()
        $pic.SizeMode = "Zoom"
        $pic.Location = New-Object System.Drawing.Point(22, 24)
        $pic.Size = New-Object System.Drawing.Size(64, 64)
        $panel.Controls.Add($pic)
    }
    $title = New-Object System.Windows.Forms.Label
    $title.Text = "NPY Viewer"
    $title.Font = New-Object System.Drawing.Font("Segoe UI", 15, [System.Drawing.FontStyle]::Bold)
    $title.Location = New-Object System.Drawing.Point(104, 20)
    $title.AutoSize = $true
    $panel.Controls.Add($title)

    $status = New-Object System.Windows.Forms.Label
    $status.Font = New-Object System.Drawing.Font("Segoe UI", 9)
    $status.ForeColor = [System.Drawing.Color]::FromArgb(70, 70, 70)
    $status.Location = New-Object System.Drawing.Point(106, 58)
    $status.Size = New-Object System.Drawing.Size(335, 40)
    $status.AutoEllipsis = $true
    $panel.Controls.Add($status)

    $bar = New-Object System.Windows.Forms.ProgressBar
    $bar.Style = "Marquee"
    $bar.MarqueeAnimationSpeed = 25
    $bar.Location = New-Object System.Drawing.Point(106, 108)
    $bar.Size = New-Object System.Drawing.Size(330, 12)
    $panel.Controls.Add($bar)

    $script:Splash = $f
    $script:Status = $status
    Set-Status $script:PendingStatus
    $f.Show()
    $f.Activate()
    [System.Windows.Forms.Application]::DoEvents()
}

$script:PendingStatus = "Starting..."
function Set-Status([string]$text) {
    $script:PendingStatus = $text
    if ($script:Status) {
        $script:Status.Text = $text
        [System.Windows.Forms.Application]::DoEvents()
    }
}

function Close-Splash {
    if ($script:Splash) {
        $script:Splash.Close()
        $script:Splash.Dispose()
        $script:Splash = $null
        $script:Status = $null
    }
}

function Pump([System.Diagnostics.Stopwatch]$sw) {
    if (-not $script:Splash -and $sw.ElapsedMilliseconds -gt $ShowAfterMs) { Show-Splash }
    if ($script:Splash) { [System.Windows.Forms.Application]::DoEvents() }
    Start-Sleep -Milliseconds 60
}

# Run a console program hidden; while it runs, show its latest output line.
function Invoke-Step([string]$exe, [string]$arguments, [string]$what) {
    $log = [System.IO.Path]::GetTempFileName()
    Set-Status $what
    $p = Start-Process -FilePath $exe -ArgumentList $arguments -WindowStyle Hidden -PassThru `
        -RedirectStandardError $log -RedirectStandardOutput "$log.out"
    $null = $p.Handle   # makes ExitCode available later (PowerShell quirk)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while (-not $p.HasExited) {
        Pump $sw
        if ($script:Splash) {
            $last = Get-Content -LiteralPath $log -Tail 1 -ErrorAction SilentlyContinue
            if ($last) { Set-Status ($what + "`n" + $last.Trim()) }
        }
    }
    $p.WaitForExit()
    $output = ""
    foreach ($f in @($log, "$log.out")) {
        if (Test-Path -LiteralPath $f) {
            $output += (Get-Content -LiteralPath $f -Raw -ErrorAction SilentlyContinue)
            Remove-Item -LiteralPath $f -ErrorAction SilentlyContinue
        }
    }
    return @{ Code = $p.ExitCode; Output = "$output".Trim() }
}

function Tail([string]$text, [int]$lines = 15) {
    $all = $text -split "`r?`n"
    return ($all | Select-Object -Last $lines) -join "`n"
}

# ----------------------------------------------------------------------- uv
function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $LocalUvDir "uv.exe"),
        (Join-Path $LocalUvDir "bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )
    foreach ($c in $candidates) { if (Test-Path -LiteralPath $c) { return $c } }
    return $null
}

function Install-Uv {
    Use-Forms
    $answer = [System.Windows.Forms.MessageBox]::Show(
        "NPY Viewer uses uv to set up Python and its packages, but uv was not found.`n`n" +
        "Install uv now?`n`n" +
        "It is downloaded from astral.sh (the official installer) and installed into`n" +
        "    $LocalUvDir`n" +
        "No admin rights are needed and PATH is not changed. Deleting that folder removes it again.",
        "NPY Viewer - uv not found", "YesNo", "Question")
    if ($answer -ne "Yes") { return $null }
    $env:UV_UNMANAGED_INSTALL = $LocalUvDir   # install there, no PATH / profile changes
    $cmd = "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; " +
           "irm https://astral.sh/uv/install.ps1 | iex"
    $r = Invoke-Step "powershell.exe" ("-NoProfile -ExecutionPolicy Bypass -Command " + (Quote $cmd)) "Installing uv..."
    $uv = Find-Uv
    if (-not $uv) {
        Show-Message ("Installing uv failed (exit code $($r.Code)).`n`n" + (Tail $r.Output) +
                      "`n`nYou can install it yourself: https://docs.astral.sh/uv/")
    }
    return $uv
}

. (Join-Path $PSScriptRoot "github.ps1")

# --------------------------------------------------------------------- main
# Variables that would pull another Python / Qt installation (e.g. conda) into
# the viewer. Removed for this launcher and the viewer only.
foreach ($name in @("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "VIRTUAL_ENV",
                    "CONDA_PREFIX", "CONDA_DLL_SEARCH_MODIFICATION_ENABLE",
                    "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH")) {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

try {
    $uv = Find-Uv
    if (-not $uv) { $uv = Install-Uv }
    if (-not $uv) { exit 2 }

    # 0) a newer version downloaded last time: install it now
    try {
        if (Test-Path -LiteralPath (Join-Path $GhPendingDir "pending.json")) {
            Set-Status "Installing the newest version of NPY Viewer..."
            $note = Install-PendingUpdate
            if ($note) { $env:NPYVIEWER_UPDATE_NOTE = $note }
        }
    } catch { }

    # 1) environment: Python + packages (fast when nothing changed)
    # --inexact: keeps the extra packages you installed (Tools -> Install Python packages)
    $r = Invoke-Step $uv ("sync --inexact --project " + (Quote $Project)) "Preparing Python and packages..."
    $pythonw = Join-Path $Project ".venv\Scripts\pythonw.exe"
    if ($r.Code -ne 0 -or -not (Test-Path -LiteralPath $pythonw)) {
        Show-Message ("Setting up the Python environment failed (uv sync, exit code $($r.Code)):`n`n" +
                      (Tail $r.Output) + "`n`nRun npyviewer-debug.bat for details.")
        exit 2
    }
    $env:NPYVIEWER_UV = $uv   # the viewer's package dialog uses the same uv

    # your extra packages: installed again when .venv was rebuilt (or the list changed)
    if ($env:APPDATA) {
        $pkgFile = Join-Path $env:APPDATA "npyviewer\packages.txt"
        $marker = Join-Path $Project ".venv\npyviewer-packages.txt"
        if (Test-Path -LiteralPath $pkgFile) {
            $want = (Get-Content -LiteralPath $pkgFile -Raw)
            $have = if (Test-Path -LiteralPath $marker) { Get-Content -LiteralPath $marker -Raw } else { "" }
            if ("$want".Trim() -and "$want" -ne "$have") {
                $python = Join-Path $Project ".venv\Scripts\python.exe"
                $r = Invoke-Step $uv ("pip install --python " + (Quote $python) + " -r " + (Quote $pkgFile)) `
                    "Installing your extra Python packages..."
                if ($r.Code -eq 0) { Copy-Item -LiteralPath $pkgFile -Destination $marker -Force }
                else { $env:NPYVIEWER_UPDATE_NOTE = "Your extra packages could not be installed (Tools -> Install Python packages)." }
            }
        }
    }

    # 2) the viewer itself; keep the startup window until its window is open
    Set-Status "Starting NPY Viewer..."
    $arguments = (@("-m", "npyviewer") + @($Files | ForEach-Object { Quote $_ })) -join " "
    # a log per start (several viewers can run at once); old ones are cleaned up
    Get-ChildItem -LiteralPath $env:TEMP -Filter "npyviewer-start-*.log" -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-1) } |
        Remove-Item -ErrorAction SilentlyContinue
    $errLog = Join-Path $env:TEMP ("npyviewer-start-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".log")
    # .venv\Scripts\pythonw.exe only starts the real interpreter as a child process,
    # so we cannot watch for the window ourselves: the viewer creates this file
    # when its window is open (see _signal_ready in src\npyviewer\app.py)
    $ready = Join-Path $env:TEMP ("npyviewer-ready-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    $env:NPYVIEWER_READY_FILE = $ready
    $p = Start-Process -FilePath $pythonw -ArgumentList $arguments -WorkingDirectory $Project `
        -PassThru -RedirectStandardError $errLog
    $null = $p.Handle
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while (-not $p.HasExited -and -not (Test-Path -LiteralPath $ready) -and $sw.ElapsedMilliseconds -lt 120000) {
        Pump $sw
    }
    Remove-Item -LiteralPath $ready -ErrorAction SilentlyContinue
    if ($p.HasExited -and $p.ExitCode -ne 0) {
        $err = Get-Content -LiteralPath $errLog -Raw -ErrorAction SilentlyContinue
        Show-Message ("NPY Viewer stopped while starting (exit code $($p.ExitCode)):`n`n" +
                      (Tail "$err") + "`n`nRun npyviewer-debug.bat for details.")
        exit 2
    }
    Close-Splash

    # 3) look for a newer version on GitHub (the viewer is already open, so nobody waits)
    try { [void](Get-UpdateInBackground) } catch { }
}
catch {
    Show-Message ("The NPY Viewer launcher failed:`n`n" + $_.Exception.Message +
                  "`n`nRun npyviewer-debug.bat for details.")
    exit 2
}
