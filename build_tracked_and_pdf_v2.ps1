Get-Process WINWORD -ErrorAction SilentlyContinue | Stop-Process -Force
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $origPath = (Get-Item "NGAT-CLMDA_FINAL_REPORT_BEFORE_ROUND2.docx").FullName
    $revPath = (Get-Item "NGAT-CLMDA_FINAL_REPORT_CLEAN.docx").FullName
    $pdfPath = (Get-Item ".").FullName + "\clean_final_rendered.pdf"
    $trkPath = (Get-Item ".").FullName + "\NGAT-CLMDA_FINAL_REPORT_TRACKED.docx"

    $docRev = $word.Documents.Open($revPath)
    $docRev.SaveAs([ref]$pdfPath, [ref]17)

    $docOrig = $word.Documents.Open($origPath)
    $docCmp = $word.CompareDocuments($docOrig, $docRev, 2, 1, $false, $true, $true, $true, $true, $true, $true, $true, $true, $true, "Authors")
    $docCmp.SaveAs([ref]$trkPath)
    $docCmp.Close([ref]$false)
    $docOrig.Close([ref]$false)
    $docRev.Close([ref]$false)

    Copy-Item $trkPath "FINAL_Tracked_version_-_anagha.docx" -Force
    if (Test-Path "c:\Users\kaart\Downloads") {
        Copy-Item $trkPath "c:\Users\kaart\Downloads\FINAL_Tracked_version_-_anagha.docx" -Force
    }
    Write-Output "Word COM exported PDF and Tracked DOCX successfully."
} finally {
    $word.Quit()
}
