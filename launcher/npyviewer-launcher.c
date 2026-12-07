/*
 * npyviewer-launcher.exe - starts NPY Viewer without any console window.
 *
 * Runs   powershell.exe -NoProfile -ExecutionPolicy Bypass -File <dir>\launcher\launch.ps1 <args>
 * where <dir> is the folder of this exe, passing the command line arguments
 * (the files to open) through unchanged. launch.ps1 finds or installs uv,
 * runs "uv sync", shows a startup window when that takes a while, and starts
 * the viewer.
 *
 * Built (on Linux) with:
 *   x86_64-w64-mingw32-windres npyviewer-launcher.rc -O coff -o launcher_res.o
 *   x86_64-w64-mingw32-gcc -municode -mwindows -O2 -s npyviewer-launcher.c launcher_res.o \
 *       -o npyviewer-launcher.exe
 */
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <wchar.h>

static void error_box(const wchar_t *text)
{
    MessageBoxW(NULL, text, L"NPY Viewer", MB_OK | MB_ICONERROR);
}

/* The arguments after the program name, exactly as they were passed. */
static const wchar_t *arguments_after_program(void)
{
    const wchar_t *p = GetCommandLineW();
    if (*p == L'"') {                       /* "C:\path with spaces\program.exe" ... */
        p++;
        while (*p && *p != L'"') p++;
        if (*p) p++;
    } else {
        while (*p && *p != L' ' && *p != L'\t') p++;
    }
    while (*p == L' ' || *p == L'\t') p++;
    return p;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmdline, int show)
{
    (void)inst; (void)prev; (void)cmdline; (void)show;

    /* folder of this exe */
    wchar_t dir[32768];
    DWORD n = GetModuleFileNameW(NULL, dir, 32768);
    if (n == 0 || n >= 32768) { error_box(L"Cannot determine the launcher's folder."); return 1; }
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = L'\0';

    wchar_t script[32768];
    _snwprintf(script, 32768, L"%ls\\launcher\\launch.ps1", dir);
    script[32767] = L'\0';
    if (GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        wchar_t msg[33000];
        _snwprintf(msg, 33000, L"Cannot find\n%ls\n\nnpyviewer-launcher.exe must stay in the NPY Viewer folder.", script);
        msg[32999] = L'\0';
        error_box(msg);
        return 1;
    }

    /* full path of PowerShell (not whatever "powershell.exe" is first on the PATH) */
    wchar_t sys[MAX_PATH];
    UINT m = GetSystemDirectoryW(sys, MAX_PATH);
    if (m == 0 || m >= MAX_PATH) { error_box(L"Cannot find the Windows system folder."); return 1; }

    const wchar_t *args = arguments_after_program();
    size_t len = wcslen(sys) + wcslen(script) + wcslen(args) + 200;
    wchar_t *cmd = (wchar_t *)HeapAlloc(GetProcessHeap(), 0, len * sizeof(wchar_t));
    if (!cmd) { error_box(L"Out of memory."); return 1; }
    _snwprintf(cmd, len,
               L"\"%ls\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoProfile -ExecutionPolicy Bypass "
               L"-WindowStyle Hidden -File \"%ls\" %ls",
               sys, script, args);
    cmd[len - 1] = L'\0';

    /* let the viewer's window come to the front although it is started indirectly */
    AllowSetForegroundWindow(ASFW_ANY);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, dir, &si, &pi)) {
        wchar_t msg[512];
        _snwprintf(msg, 512, L"Could not start PowerShell (error %lu).", GetLastError());
        msg[511] = L'\0';
        error_box(msg);
        return 1;
    }

    /* launch.ps1 exits once the viewer's window is open:
       0 = fine, 2 = it has shown a message itself, anything else = it could not run */
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code != 0 && code != 2) {
        wchar_t msg[600];
        _snwprintf(msg, 600,
                   L"The NPY Viewer launcher could not run (exit code %lu).\n\n"
                   L"PowerShell scripts may be blocked on this computer.\n"
                   L"Run npyviewer-debug.bat to start the viewer with a console instead.", code);
        msg[599] = L'\0';
        error_box(msg);
        return (int)code;
    }
    return 0;
}
