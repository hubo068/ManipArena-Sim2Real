param([Parameter(Mandatory)][string]$Server,[Parameter(Mandatory)][string]$Remote,[switch]$UseExistingLogin,[switch]$Dialog,[switch]$UploadOnly,[switch]$CheckSetup)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$conf = Get-Content -LiteralPath "$PSScriptRoot/configs/v02.json" -Raw | ConvertFrom-Json
if ($conf.new -ne '2bbd124d4554bccbf12a2ec115176cca09612c55') {throw 'Unexpected revision'}
# SSH configuration and keys remain outside the repository.
if ($Server -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_@.-]*$') {throw 'Use an SSH config alias or user@host'}
if ($Remote -notmatch '^/[a-zA-Z0-9_./+-]+/v02$' -or $Remote.Contains('..')) {throw 'Expected an absolute path ending in /v02'}
$flags=@('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15')
if ($CheckSetup) {
    python -B -X utf8 -c "import sys;sys.path.insert(0,'src');import download02 as m; items=sum(m.index['tasks'].values(),[]); assert len(items)==6660 and all(m.in_scope(p) for p,n,h in items);print('OK: expected sim manifest, 6660 entries')"
    if ($LASTEXITCODE) {throw 'Preflight failed'}
    return
}
if (!$UploadOnly) {
    $loginArgs=@()
    if ($Dialog) {$loginArgs=@('--dialog')}
    elseif (!$UseExistingLogin) {$loginArgs=@('--prompt')}
    python -B -X utf8 src/download02.py @loginArgs
    if ($LASTEXITCODE) {throw 'Transfer stopped. Inspect the status above for access, network, or integrity errors.'}
}
python -B -X utf8 src/download02.py --check
if ($LASTEXITCODE) {throw 'Local dataset is incomplete.'}
Write-Output 'Local verification complete. Starting limited-rate transfer.'
$batch='inbox_'+[guid]::NewGuid().ToString('N')
ssh @flags $server "cd $remote && test -f src/promote02.py && mkdir $batch"
if ($LASTEXITCODE) {throw 'Staging failed'}
scp @flags -r -l 60000 "raw/$($conf.new)/sim" "${server}:$remote/$batch/"
if ($LASTEXITCODE) {throw "Staging incomplete in $batch"}
ssh @flags $server "cd $remote && nice -n 15 ionice -c 3 python -B src/promote02.py $batch && bash run02.sh download --check && bash run02.sh profile"
if ($LASTEXITCODE) {throw 'A10 verification or profiling failed.'}
Write-Output "A10 verified. See $remote/data/profile02.json"
