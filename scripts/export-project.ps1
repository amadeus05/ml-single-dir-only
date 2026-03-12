param(
    [string]$RootPath = ".",
    [string]$OutputPath = ".\project-export.txt",
    [string[]]$ExcludeDirectories = @(
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".pytest-tmp",
        "node_modules",
        "dist",
        "build",
        "data"
    ),
    [string[]]$ExcludeExtensions = @(
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".7z",
        ".rar",
        ".tar",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".pyc",
        ".pyo",
        ".pyd",
        ".dll",
        ".exe",
        ".so",
        ".bin",
        ".mp3",
        ".mp4",
        ".mov",
        ".avi"
    )
)

$ErrorActionPreference = "Stop"

function Test-ExcludedDirectory {
    param(
        [string]$RelativePath,
        [string[]]$ExcludedNames
    )

    if ([string]::IsNullOrWhiteSpace($RelativePath)) {
        return $false
    }

    $parts = $RelativePath -split "[/\\]"
    foreach ($part in $parts) {
        if ($ExcludedNames -contains $part) {
            return $true
        }
    }

    return $false
}

function Test-BinaryExtension {
    param(
        [string]$Extension,
        [string[]]$ExcludedExtensionsList
    )

    if ([string]::IsNullOrWhiteSpace($Extension)) {
        return $false
    }

    return $ExcludedExtensionsList -contains $Extension.ToLowerInvariant()
}

function Get-RelativePathSafe {
    param(
        [string]$BasePath,
        [string]$TargetPath
    )

    $baseUri = [System.Uri]((Resolve-Path $BasePath).Path.TrimEnd('\') + "\")
    $targetUri = [System.Uri](Resolve-Path $TargetPath).Path
    $relativeUri = $baseUri.MakeRelativeUri($targetUri)
    return [System.Uri]::UnescapeDataString($relativeUri.ToString()).Replace("/", "\")
}

$resolvedRoot = (Resolve-Path $RootPath).Path
$resolvedOutput = [System.IO.Path]::GetFullPath($OutputPath)
$outputDirectory = Split-Path -Parent $resolvedOutput

if (-not [string]::IsNullOrWhiteSpace($outputDirectory) -and -not (Test-Path $outputDirectory)) {
    New-Item -ItemType Directory -Path $outputDirectory | Out-Null
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$writer = New-Object System.IO.StreamWriter($resolvedOutput, $false, $utf8NoBom)

try {
    $writer.WriteLine("Project export generated: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")")
    $writer.WriteLine("Root: $resolvedRoot")
    $writer.WriteLine("")

    $files = Get-ChildItem -Path $resolvedRoot -File -Recurse -ErrorAction SilentlyContinue |
        Sort-Object FullName

    foreach ($file in $files) {
        $relativePath = Get-RelativePathSafe -BasePath $resolvedRoot -TargetPath $file.FullName

        if ($resolvedOutput -eq $file.FullName) {
            continue
        }

        if (Test-ExcludedDirectory -RelativePath $relativePath -ExcludedNames $ExcludeDirectories) {
            continue
        }

        if (Test-BinaryExtension -Extension $file.Extension -ExcludedExtensionsList $ExcludeExtensions) {
            continue
        }

        $content = $null
        try {
            $content = [System.IO.File]::ReadAllText($file.FullName, [System.Text.Encoding]::UTF8)
        }
        catch {
            try {
                $content = [System.IO.File]::ReadAllText($file.FullName, [System.Text.Encoding]::Unicode)
            }
            catch {
                try {
                    $content = [System.IO.File]::ReadAllText($file.FullName, [System.Text.Encoding]::ASCII)
                }
                catch {
                    continue
                }
            }
        }

        $writer.WriteLine("===== FILE: $relativePath =====")
        $writer.WriteLine($content)
        if (-not $content.EndsWith([Environment]::NewLine)) {
            $writer.WriteLine("")
        }
        $writer.WriteLine("===== END FILE: $relativePath =====")
        $writer.WriteLine("")
    }
}
finally {
    $writer.Dispose()
}

Write-Host "Export completed: $resolvedOutput"
