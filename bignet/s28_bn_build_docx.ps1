# Build BIG-Net_manuscript_v3.docx and .pdf from the markdown source, through MS Word (COM).
# The HTML is inserted into a blank document (opening the HTML and saving it as docx hangs in Word 16).
$ErrorActionPreference = "Stop"
$code = Split-Path -Parent $PSScriptRoot
$py = Join-Path $code ".venv\Scripts\python.exe"
& $py (Join-Path $PSScriptRoot "s28_bn_build_docx.py")
if ($LASTEXITCODE -ne 0) { throw "html build failed" }

$man = Join-Path $code "outputs\bignet\manuscript"
$html = Join-Path $man "BIG-Net_manuscript_v3.html"
$docx = [string](Join-Path $man "BIG-Net_manuscript_v3.docx")
$pdf = [string](Join-Path $man "BIG-Net_manuscript_v3.pdf")
$sw = [Diagnostics.Stopwatch]::StartNew()

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Add()
    $ps = $doc.PageSetup
    $ps.PaperSize = 7          # A4
    $ps.TopMargin = 72; $ps.BottomMargin = 72; $ps.LeftMargin = 72; $ps.RightMargin = 72
    $doc.Range().InsertFile($html)
    "inserted $($sw.Elapsed.TotalSeconds)"
    $n = $doc.InlineShapes.Count
    for ($k = 1; $k -le $n; $k++) {
        $s = $doc.InlineShapes.Item($k)
        try { $s.LinkFormat.SavePictureWithDocument = $true; $s.LinkFormat.BreakLink() } catch {}
        $s = $doc.InlineShapes.Item($k)
        if ($s.Width -gt 451) { $r = 451 / $s.Width; $s.Height = $s.Height * $r; $s.Width = 451 }
    }
    "pictures $($sw.Elapsed.TotalSeconds)"
    $nt = $doc.Tables.Count
    for ($k = 1; $k -le $nt; $k++) {
        $t = $doc.Tables.Item($k)
        $t.PreferredWidthType = 2; $t.PreferredWidth = 100
        $t.Rows.AllowBreakAcrossPages = 0
        $t.Range.ParagraphFormat.SpaceAfter = 0
        $t.Range.ParagraphFormat.SpaceBefore = 0
        $t.Range.ParagraphFormat.LineSpacingRule = 0
        $t.Range.Font.Name = "Times New Roman"; $t.Range.Font.Size = 8.5
        $b = $t.Rows.Last.Borders.Item(-3); $b.LineStyle = 1; $b.LineWidth = 12
        $b = $t.Rows.First.Borders.Item(-1); $b.LineStyle = 1; $b.LineWidth = 12
        $b = $t.Rows.First.Borders.Item(-3); $b.LineStyle = 1; $b.LineWidth = 6
        $t.Rows.First.HeadingFormat = -1
    }
    foreach ($p in @($doc.Paragraphs)) {
        $tx = $p.Range.Text
        $m = [regex]::Match($tx, "^(Fig\.|Table) S?\d+[a-z]?\.")
        if ($m.Success) {
            if ($p.Range.Information(12)) { continue }   # inside a table
            $p.Range.Font.Bold = 0; $p.Range.Font.Size = 11; $p.Range.Font.Name = "Times New Roman"
            $r = $p.Range.Duplicate; $r.SetRange($p.Range.Start, $p.Range.Start + $m.Length); $r.Font.Bold = 1
            if ($tx.StartsWith("Table ")) { $p.KeepWithNext = -1 }
        }
    }
    "tables $($sw.Elapsed.TotalSeconds)"
    foreach ($lp in @($doc.ListParagraphs)) { $lp.Range.Font.Name = "Times New Roman"; $lp.Range.Font.Size = 12 }
    $t = $doc.Tables.Item($doc.Tables.Count)
    "check: table body bold=$($t.Cell(2,1).Range.Font.Bold) header bold=$($t.Cell(1,1).Range.Font.Bold)"
    $ps.LineNumbering.Active = -1
    $ps.LineNumbering.RestartMode = 2
    $ps.LineNumbering.CountBy = 1
    $null = $doc.Sections.Item(1).Footers.Item(1).PageNumbers.Add(1, $true)
    $src = Join-Path $man "BIG-Net_manuscript_v3_source.md"
    $m = [regex]::Match([IO.File]::ReadAllText($src), 'title:\s*"(.*)"')
    if ($m.Success) {
        $tp = [System.__ComObject].InvokeMember("Item", "GetProperty", $null, $doc.BuiltInDocumentProperties, @("Title"))
        [void][System.__ComObject].InvokeMember("Value", "SetProperty", $null, $tp, @($m.Groups[1].Value))
    }
    $doc.SaveAs2($docx, 16)
    "saved $($sw.Elapsed.TotalSeconds)"
    $doc.SaveAs2($pdf, 17)
    "pdf $($sw.Elapsed.TotalSeconds)  pages=$($doc.ComputeStatistics(2))"
    $doc.Close($false)
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
