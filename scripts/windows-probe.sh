#!/bin/sh
# windows-probe.sh — narrow Windows interop helper.
# Fixed command set only. Raw PowerShell is not accepted.
#
# Usage:
#   scripts/windows-probe.sh c-free
#   scripts/windows-probe.sh toolchain
#   scripts/windows-probe.sh test-path <known-windows-path>
#   scripts/windows-probe.sh vulkaninfo-summary
#   scripts/windows-probe.sh nasm-version
#
# Exit: 0 measured or exact-path miss; 2 usage; 3 sandbox/helper unavailable.

set -u

PS_EXE="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"

KNOWN_PATHS="
C:\\VulkanSDK\\1.4.363.0
C:\\VulkanSDK\\1.4.363.0\\Bin\\glslangValidator.exe
C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat
C:\\Windows\\System32\\vulkaninfo.exe
C:\\Program Files\\NASM\\nasm.exe
C:\\Program Files (x86)\\NASM\\nasm.exe
C:\\nasm\\nasm.exe
"

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

is_known_path() {
    want=$1
    printf '%s\n' "$KNOWN_PATHS" | grep -F -x -- "$want" >/dev/null 2>&1
}

run_ps() {
    # $1 = fixed PowerShell command text
    if [ ! -e "$PS_EXE" ]; then
        printf 'windows_probe=UNAVAILABLE reason=missing_powershell path=%s\n' "$PS_EXE"
        return 3
    fi
    scratch="${TMPDIR:-}"
    if [ -z "$scratch" ] || [ ! -d "$scratch" ] || [ ! -w "$scratch" ]; then
        scratch="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)/tmp"
        mkdir -p "$scratch"
    fi
    err=$(mktemp "$scratch/windows-probe-err.XXXXXX" 2>/dev/null || echo "$scratch/windows-probe-err.$$")
    out=$("$PS_EXE" -NoProfile -NonInteractive -Command "$1" 2>"$err")
    rc=$?
    if [ "$rc" -ne 0 ]; then
        reason=$(tr '\n' ' ' < "$err" 2>/dev/null || true)
        rm -f "$err"
        printf 'windows_probe=UNAVAILABLE reason=exec_failed rc=%s detail=%s\n' "$rc" "$reason"
        return 3
    fi
    rm -f "$err"
    printf '%s\n' "$out"
    return 0
}

cmd=${1:-}
case "$cmd" in
    -h|--help|"")
        usage
        [ -n "$cmd" ] && exit 0
        exit 2
        ;;
    c-free)
        run_ps '"C: free_gb={0:N1}" -f ((Get-PSDrive C).Free/1GB)'
        ;;
    toolchain)
        run_ps '
$paths = @(
  "C:\VulkanSDK\1.4.363.0",
  "C:\VulkanSDK\1.4.363.0\Bin\glslangValidator.exe",
  "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
  "C:\Windows\System32\vulkaninfo.exe",
  "C:\Program Files\NASM\nasm.exe",
  "C:\Program Files (x86)\NASM\nasm.exe",
  "C:\nasm\nasm.exe"
)
foreach ($p in $paths) { Write-Output ("{0} exists={1}" -f $p, (Test-Path -LiteralPath $p)) }
'
        ;;
    test-path)
        path=${2:-}
        if [ -z "$path" ] || ! is_known_path "$path"; then
            printf 'windows_probe=DENIED reason=path_not_on_allowlist path=%s\n' "$path"
            exit 2
        fi
        # Literal path is from the allowlist above.
        run_ps "Write-Output (\"$path exists=\" + (Test-Path -LiteralPath \"$path\"))"
        ;;
    vulkaninfo-summary)
        run_ps '& "C:\Windows\System32\vulkaninfo.exe" --summary'
        ;;
    nasm-version)
        run_ps '
$candidates = @(
  "C:\Program Files\NASM\nasm.exe",
  "C:\Program Files (x86)\NASM\nasm.exe",
  "C:\nasm\nasm.exe"
)
$found = $false
foreach ($p in $candidates) {
  if (Test-Path -LiteralPath $p) {
    Write-Output ("nasm_path=" + $p)
    & $p -v
    $found = $true
    break
  }
}
if (-not $found) { Write-Output "nasm=NOT_ON_KNOWN_PATHS" }
'
        ;;
    *)
        printf 'windows_probe=DENIED reason=unknown_subcommand cmd=%s\n' "$cmd"
        usage
        exit 2
        ;;
esac
