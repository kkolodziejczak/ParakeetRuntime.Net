# Checks the release files in artifacts\release\<version> that Build-Release.ps1 made, before
# signing and again after it:
#
#   - the folder holds exactly parakeet-runtime.exe and its documents, and the exe starts and
#     reports the version;
#   - the packages are ParakeetRuntime.Net <version> with the library, its readme and the notices,
#     and ParakeetRuntime.Net.Testing <version> with the fakes and its readme, depending on exactly
#     ParakeetRuntime.Net <version>;
#   - with -ExpectedSignerThumbprint, the exe, the DLL inside each package and each package itself
#     are signed by that certificate, with a timestamp.
param(
    [Parameter(Mandatory = $true)] [ValidatePattern('^\d+\.\d+\.\d+$')] [string]$Version,
    [string]$ExpectedSignerThumbprint = ''
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
# SignedCms ships with PowerShell 7 as System.Security.Cryptography.Pkcs, and with .NET Framework
# (Windows PowerShell 5.1) inside System.Security.
try { Add-Type -AssemblyName System.Security.Cryptography.Pkcs } catch { Add-Type -AssemblyName System.Security }

$root = Split-Path -Parent $PSScriptRoot
$output = Join-Path $root "artifacts\release\$Version"
$folder = Join-Path $output "ParakeetRuntime.Net-$Version-win-x64"
$exe = Join-Path $folder 'parakeet-runtime.exe'
$packageIds = @('ParakeetRuntime.Net', 'ParakeetRuntime.Net.Testing')

function Assert-Signed([string]$Path) {
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $ExpectedSignerThumbprint) {
        throw "'$Path' signature is '$($signature.Status)' from '$($signature.SignerCertificate.Subject)'; expected certificate $ExpectedSignerThumbprint."
    }
    if ($null -eq $signature.TimeStamperCertificate) { throw "'$Path' signature has no timestamp." }
    return $signature.SignerCertificate
}

$expectedFiles = @('LICENSE', 'README.md', 'THIRD-PARTY-NOTICES.md', 'parakeet-runtime.exe')
$actualFiles = @(Get-ChildItem -LiteralPath $folder -Recurse -File | ForEach-Object { $_.FullName.Substring($folder.Length + 1) })
if (Compare-Object $expectedFiles $actualFiles) {
    throw "The release folder holds '$($actualFiles -join "', '")'; expected '$($expectedFiles -join "', '")'."
}

$reported = (& $exe --version | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $reported -notmatch "^$([regex]::Escape($Version))(\+|$)") {
    throw "parakeet-runtime.exe --version exited with $LASTEXITCODE and printed '$reported'; expected version $Version."
}

function Assert-PackageSigned([string]$PackagePath, [string]$Unpacked, [string]$Library) {
    $certificate = Assert-Signed $Library
    $fingerprint = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($certificate.RawData)) -replace '-', ''
    dotnet nuget verify $PackagePath --all --certificate-fingerprint $fingerprint
    if ($LASTEXITCODE -ne 0) { throw "dotnet nuget verify of $(Split-Path -Leaf $PackagePath) failed with exit code $LASTEXITCODE." }
    # dotnet nuget verify only warns (NU3027) when the package signature has no timestamp.
    $cms = New-Object Security.Cryptography.Pkcs.SignedCms
    $cms.Decode([IO.File]::ReadAllBytes((Join-Path $Unpacked '.signature.p7s')))
    if (-not ($cms.SignerInfos[0].UnsignedAttributes | Where-Object { $_.Oid.Value -eq '1.2.840.113549.1.9.16.2.14' })) {
        throw "The signature of $(Split-Path -Leaf $PackagePath) has no timestamp."
    }
}

function Assert-Package([string]$Id) {
    $packagePath = Join-Path $output "$Id.$Version.nupkg"
    $unpacked = Join-Path ([IO.Path]::GetTempPath()) "parakeet-runtime-package-$([guid]::NewGuid().ToString('N'))"
    try {
        [IO.Compression.ZipFile]::ExtractToDirectory($packagePath, $unpacked)
        $metadata = ([xml](Get-Content -LiteralPath (Join-Path $unpacked "$Id.nuspec") -Raw)).package.metadata
        if ($metadata.id -ne $Id -or $metadata.version -ne $Version) {
            throw "The package is '$($metadata.id)' $($metadata.version); expected $Id $Version."
        }
        $library = Join-Path $unpacked "lib\net10.0\$Id.dll"
        $required = @($library, (Join-Path $unpacked 'README.md'))
        if ($Id -eq 'ParakeetRuntime.Net') { $required += Join-Path $unpacked 'THIRD-PARTY-NOTICES.md' }
        foreach ($file in $required) {
            if (-not (Test-Path -LiteralPath $file)) { throw "$Id has no $($file.Substring($unpacked.Length + 1))." }
        }
        $dependencies = @($metadata.dependencies.group.dependency | Where-Object { $_ } | ForEach-Object { "$($_.id) $($_.version)" })
        if ($Id -eq 'ParakeetRuntime.Net.Testing' -and $dependencies -notcontains "ParakeetRuntime.Net [$Version]") {
            throw "$Id depends on '$($dependencies -join "', '")'; expected exactly ParakeetRuntime.Net [$Version]."
        }
        if ($ExpectedSignerThumbprint) { Assert-PackageSigned $packagePath $unpacked $library }
    }
    finally {
        if (Test-Path -LiteralPath $unpacked) { Remove-Item -LiteralPath $unpacked -Recurse -Force }
    }
}

$expectedPackages = @($packageIds | ForEach-Object { "$_.$Version.nupkg" })
$packages = @(Get-ChildItem -LiteralPath $output -Filter '*.nupkg' -File | ForEach-Object Name)
if (Compare-Object $expectedPackages $packages) {
    throw "Expected the packages '$($expectedPackages -join "', '")' in $output; found '$($packages -join "', '")'."
}
if ($ExpectedSignerThumbprint) { Assert-Signed $exe | Out-Null }
foreach ($id in $packageIds) { Assert-Package $id }
Write-Host "Release files for $Version are complete$(if ($ExpectedSignerThumbprint) { ' and signed' })."
