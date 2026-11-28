; Inno Setup script for the Windows installer (built by .github/workflows/release.yml).
; Expects the files to install in packaging\windows\stage and /DMyAppVersion=x.y.z.
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#define MyAppName "Dither Girl"
#define MyAppExe "DitherGirl.exe"

[Setup]
AppId={{6C1C3F0E-2B7A-4E5B-9D7E-D17E46125640}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=gizmo564
AppPublisherURL=https://github.com/gizmo564/dithergirl
DefaultDirName={autopf}\Dither Girl
DefaultGroupName=Dither Girl
DisableProgramGroupPage=yes
LicenseFile=stage\LICENSE.txt
OutputDir=output
OutputBaseFilename=DitherGirl-{#MyAppVersion}-windows-setup
SetupIconFile=..\..\brand\icon.ico
UninstallDisplayIcon={app}\icon.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Dither Girl"; Filename: "{app}\{#MyAppExe}"; IconFilename: "{app}\icon.ico"
Name: "{autodesktop}\Dither Girl"; Filename: "{app}\{#MyAppExe}"; IconFilename: "{app}\icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "{cm:LaunchProgram,Dither Girl}"; Flags: nowait postinstall skipifsilent
