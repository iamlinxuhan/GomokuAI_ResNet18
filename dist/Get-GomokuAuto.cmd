@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "GOMOKU_ASSET_DIR=%~dp0"
echo Gomoku AI - Automatic Windows build
echo Checks local parts first. Missing parts will be downloaded from GitHub.
echo Allow 18 GB free for the parts, ZIP and extracted folder.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$dir = $env:GOMOKU_ASSET_DIR;" ^
  "$base = 'https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/';" ^
  "$zip = 'GomokuAI-Windows-Auto.zip';" ^
  "$wanted = 'b2577feee9eb900f5f3268ce645a2f51b5e234401bb4217e7472c2c53a87a0ee';" ^
  "$hashes = @('c6d626feecd3619c83ef7dba7274ee4c5d8fba2ce1a4ec5672baac85594c4edb','b98decadbc1a94d53d9b4ec74cc544eb524f7cc0a83957a7d88ebb88800aa900','cebfa3f3ff25b4eb9f1284ac0375455bbcdf9356d17d8e6b1748123142b662ab','2e5f128b01a10c50730b5d5357dcad3e0c6c05fdc31c9ba9876f1b1f24366027','e8a907d3a820dd5becab3a275dde5ad42c6adc9eb8179dfe6379f25213bc0613','a185aec7d5cc567644fe62c9ab4a88f6be63fb4df5bf8caf90cdb6dab0e9d3a3','32e53d8dccac0880dc28386c25c6ba613988fbe872a7f9d719560ba088dceaa6','878ba11a233dd8b297129cebebc2f482215dc89666414a1d4d79124cc47c8e54');" ^
  "function Test-GomokuFile([string] $path,[string] $expected) {" ^
  "  if (-not [System.IO.File]::Exists($path)) { return $false };" ^
  "  $sha=[System.Security.Cryptography.SHA256]::Create();" ^
  "  try {" ^
  "    $reader=[System.IO.File]::OpenRead($path);" ^
  "    try { $value=[BitConverter]::ToString($sha.ComputeHash($reader)).Replace('-','') } finally { $reader.Dispose() };" ^
  "    return $value -eq $expected;" ^
  "  } finally { $sha.Dispose() };" ^
  "};" ^
  "function Save-GomokuStream([System.IO.Stream] $stream,[string] $path,[string] $expected) {" ^
  "  $tmp = $path + '.' + [Guid]::NewGuid().ToString('N') + '.partial';" ^
  "  $handle = [System.IO.File]::Open($tmp,'CreateNew','Write','None');" ^
  "  try {" ^
  "    try {" ^
  "      $block = New-Object byte[] 1048576;" ^
  "      $watch = [Diagnostics.Stopwatch]::StartNew();" ^
  "      while (($count = $stream.Read($block,0,$block.Length)) -gt 0) {" ^
  "        $handle.Write($block,0,$count);" ^
  "        if ($watch.Elapsed.TotalSeconds -ge 15) {" ^
  "          Write-Host ('  Downloaded {0:N1} MiB of this part' -f ($handle.Length / 1MB));" ^
  "          $watch.Restart();" ^
  "        };" ^
  "      };" ^
  "    } finally { $handle.Dispose() };" ^
  "    if (-not (Test-GomokuFile $tmp $expected)) {throw ('Download checksum mismatch: ' + $path)};" ^
  "    [System.IO.File]::Move($tmp,$path);" ^
  "  } finally { if ([System.IO.File]::Exists($tmp)) {[System.IO.File]::Delete($tmp)} }" ^
  "};" ^
  "$dest = [System.IO.Path]::Combine($dir,$zip);" ^
  "if (Test-Path -LiteralPath $dest) {" ^
  "  if (Test-GomokuFile $dest $wanted) {Write-Host 'The existing ZIP is valid.'; exit 0};" ^
  "  throw 'The output ZIP already exists and differs. Move it elsewhere first.';" ^
  "};" ^
  "$paths = @();" ^
  "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12;" ^
  "for ($i=0; $i -lt $hashes.Count; $i++) {" ^
  "  $name = $zip + '.' + ($i+1).ToString('000');" ^
  "  $file = [System.IO.Path]::Combine($dir,$name);" ^
  "  Write-Host ('Checking ' + $name);" ^
  "  if (Test-Path -LiteralPath $file) {" ^
  "    if (-not (Test-GomokuFile $file $hashes[$i])) {throw ('Invalid file. Move it elsewhere before retrying: ' + $name)};" ^
  "  } else {" ^
  "    Write-Host ('Downloading ' + $base + $name);" ^
  "    for ($attempt=1; $attempt -le 3; $attempt++) {" ^
  "      $web=New-Object System.Net.WebClient;" ^
  "      try {" ^
  "        $inputFile=$web.OpenRead($base+$name);" ^
  "        try { Save-GomokuStream $inputFile $file $hashes[$i] } finally { $inputFile.Dispose() };" ^
  "        break;" ^
  "      } catch [System.Net.WebException] {" ^
  "        if ($attempt -ge 3) {throw};" ^
  "        Write-Host ('  Network error. Retrying ' + $name);" ^
  "        Start-Sleep -Seconds (3*$attempt);" ^
  "      } finally { $web.Dispose() };" ^
  "    };" ^
  "  };" ^
  "  $paths += $file;" ^
  "};" ^
  "Write-Host 'Joining the verified parts...';" ^
  "$partial=$dest + '.' + [Guid]::NewGuid().ToString('N') + '.partial';" ^
  "$stream=[System.IO.File]::Open($partial,'CreateNew','Write','None');" ^
  "try {" ^
  "  try {" ^
  "    foreach ($file in $paths) {" ^
  "      $source=[System.IO.File]::OpenRead($file);" ^
  "      try { $source.CopyTo($stream,1048576) } finally { $source.Dispose() };" ^
  "    };" ^
  "  } finally { $stream.Dispose() };" ^
  "  Write-Host 'Checking the complete ZIP...';" ^
  "  if (-not (Test-GomokuFile $partial $wanted)) { throw 'Combined ZIP checksum mismatch.' };" ^
  "  [System.IO.File]::Move($partial,$dest);" ^
  "} finally { if ([System.IO.File]::Exists($partial)) {[System.IO.File]::Delete($partial)} };" ^
  "Write-Host ('Ready: '+$dest);" ^
  "Write-Host ('SHA-256: '+$wanted);" ^
  "exit 0;"
set "GOMOKU_RESULT=%ERRORLEVEL%"
if not "%GOMOKU_RESULT%"=="0" echo Check your network and free space. Completed parts can be reused.
if /I not "%~1"=="--no-pause" pause
exit /b %GOMOKU_RESULT%
