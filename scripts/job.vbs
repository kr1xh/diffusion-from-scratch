' Runs "python -m <module> <args>" from the repo root with no console window, for a scheduled task:
'   schtasks /Create /TN <name> /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\job.vbs <module> <args...>"
'   schtasks /Run /TN <name>
' Output is appended to results\<module>.log. An argument with a space is wrapped in quotes.
Option Explicit
Dim shell, fso, repo, args, i, a, cmd, name
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
Set args = WScript.Arguments
If args.Count = 0 Then WScript.Quit 2
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
name = args(0)
cmd = ".venv\Scripts\python.exe -m " & name
For i = 1 To args.Count - 1
  a = args(i)
  If InStr(a, " ") > 0 Then a = """" & a & """"
  cmd = cmd & " " & a
Next
shell.Run "cmd /c " & cmd & " >> results\" & name & ".log 2>&1", 0, True
