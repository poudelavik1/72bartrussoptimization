# Styles Report.docx (made by build_report.py) like the original report:
# Times New Roman, bold black headings, A4, bordered tables. Then exports Report.pdf.
#   powershell -ExecutionPolicy Bypass -File diff_fe\style_report.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$docx = Join-Path $root 'Report.docx'
$pdf  = Join-Path $root 'Report.pdf'
function Log($m) { Write-Output ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$word.ScreenUpdating = $false
try {
    Log 'opening'
    $doc = $word.Documents.Open($docx, $false, $false, $false)
    $word.Options.CheckGrammarAsYouType = $false
    $word.Options.CheckSpellingAsYouType = $false

    $ps = $doc.PageSetup
    $ps.PaperSize = 7            # A4
    $ps.TopMargin = 72; $ps.BottomMargin = 72; $ps.LeftMargin = 72; $ps.RightMargin = 72
    Log 'page set'

    foreach ($name in @('Normal', 'Body Text', 'First Paragraph', 'Compact')) {
        try {
            $s = $doc.Styles.Item($name)
            $s.Font.Name = 'Times New Roman'; $s.Font.Size = 11; $s.Font.Color = 0
            $s.ParagraphFormat.SpaceAfter = 6
            if ($name -ne 'Compact') { $s.ParagraphFormat.Alignment = 3 }
        } catch {}
    }
    foreach ($name in @('Caption', 'Image Caption', 'Table Caption')) {
        try {
            $s = $doc.Styles.Item($name)
            $s.Font.Name = 'Times New Roman'; $s.Font.Size = 10; $s.Font.Italic = $false; $s.Font.Color = 0
            $s.ParagraphFormat.Alignment = 1
        } catch {}
    }
    $h = @{ 'Title' = 16; 'Heading 1' = 12; 'Heading 2' = 11; 'Heading 3' = 11; 'Author' = 11 }
    foreach ($name in $h.Keys) {
        try {
            $s = $doc.Styles.Item($name)
            $s.Font.Name = 'Times New Roman'; $s.Font.Size = $h[$name]
            $s.Font.Bold = ($name -ne 'Author'); $s.Font.Italic = $false; $s.Font.Color = 0
            $s.ParagraphFormat.SpaceBefore = 12; $s.ParagraphFormat.SpaceAfter = 6
            if ($name -eq 'Title' -or $name -eq 'Author') { $s.ParagraphFormat.Alignment = 1 }
        } catch {}
    }
    Log 'styles set'

    $n = $doc.Tables.Count
    for ($i = 1; $i -le $n; $i++) {
        $t = $doc.Tables.Item($i)
        $t.Rows.Alignment = 1
        $t.Borders.Enable = 1
        $t.PreferredWidthType = 2            # percent
        $t.PreferredWidth = 100
        $rng = $t.Range
        $rng.ParagraphFormat.Alignment = 1
        $rng.ParagraphFormat.SpaceAfter = 0
        $rng.ParagraphFormat.SpaceBefore = 0
        if ($rng.InlineShapes.Count -gt 0) { $rng.Font.Size = 10; continue }
        $cols = $t.Columns.Count
        if ($cols -ge 9) { $rng.Font.Size = 7 } elseif ($cols -ge 6) { $rng.Font.Size = 8.5 } else { $rng.Font.Size = 9.5 }
        $rng.Font.Name = 'Times New Roman'
        $t.TopPadding = 0; $t.BottomPadding = 0
        $hdr = $t.Rows.Item(1)
        $hdr.Range.Font.Bold = $true
        $hdr.HeadingFormat = -1
        $hdr.Shading.BackgroundPatternColor = 15132390
        Log "table $i of $n ($cols columns)"
    }

    $null = $doc.Sections.Item(1).Footers.Item(1).PageNumbers.Add(1, $true)
    $word.ScreenUpdating = $true
    $doc.Save()
    Log 'saved docx'
    $doc.SaveAs2([string]$pdf, 17)        # 17 = wdFormatPDF
    Log 'exported pdf'
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
