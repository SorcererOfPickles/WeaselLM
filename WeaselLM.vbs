' WeaselLM silent launcher: no console window, stderr captured to launcher.log
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")

root = fso.GetParentFolderName(WScript.ScriptFullName)
base = sh.ExpandEnvironmentStrings("%USERPROFILE%") & "\.weasellm"
If Not fso.FolderExists(base) Then fso.CreateFolder base
logDir = base & "\logs"
If Not fso.FolderExists(logDir) Then fso.CreateFolder logDir

py = root & "\.python\pythonw.exe"
If Not fso.FileExists(py) Then py = "pythonw"

cmd = "cmd /c """"" & py & """ -m weasellm.main ui 1>>""" & logDir & "\launcher.log"" 2>&1"""
sh.Environment("PROCESS")("PYTHONPATH") = root & "\.deps;" & root
sh.Run cmd, 0, False
