@echo off
setlocal
set "SALLY_SPEECH_PROJECT=%~dp0."
if not exist "%~dp0SallySpeechIsland\app-8.4\Island.exe" (
    dotnet build "%~dp0SallySpeechIsland\Island.csproj" -c Release -o "%~dp0SallySpeechIsland\app-8.4"
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
start "" "%~dp0SallySpeechIsland\app-8.4\Island.exe" %*
