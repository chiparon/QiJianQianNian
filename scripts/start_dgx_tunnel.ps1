param([string]$SshAlias = 'dgx', [string]$TailnetHost = 'spark-3082', [int]$Port = 18786)
$ErrorActionPreference = 'Stop'
$route = @()
if (Get-Command tailscale -ErrorAction SilentlyContinue) {
    $raw = tailscale status --json 2>$null
    if ($LASTEXITCODE -eq 0) {
        $state = $raw | ConvertFrom-Json
        $matchesOnline = @($state.Peer.PSObject.Properties.Value | Where-Object {
            $_.HostName -eq $TailnetHost -and $_.OS -eq 'linux' -and $_.Online
        })
        if ($matchesOnline.Count -eq 1) {
            $ip = $matchesOnline[0].TailscaleIPs | Where-Object { $_ -notmatch ':' } | Select-Object -First 1
            $identity = (ssh -G $SshAlias 2>$null | Select-String '^hostname\s+' | Select-Object -First 1).ToString() -replace '^hostname\s+', ''
            if ($ip -and $identity -eq "$TailnetHost.local") {
                $route = @('-o', "HostName=$ip", '-o', "HostKeyAlias=$identity")
            }
        }
    }
}
ssh @route -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ExitOnForwardFailure=yes -o ServerAliveInterval=25 -N -L "127.0.0.1:${Port}:127.0.0.1:8786" $SshAlias
exit $LASTEXITCODE
