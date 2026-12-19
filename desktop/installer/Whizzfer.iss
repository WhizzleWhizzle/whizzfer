; Whizzfer Desktop Windows Installer (Inno Setup 6)
; Compiles the complete self-contained portable folder (Whizzfer.exe + bundled server +
; engine DLLs + data tables + isolated portable Python runtime) into a single Setup.exe.
;
; Usage:
;   iscc /DMyAppVersion=1.0.0 /DSourceDir=dist\WhizzferDesktop /DOutputDir=dist\release /DOutputBase=Whizzfer-v1.0.0-Windows-x64-Setup desktop\installer\Whizzfer.iss

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\WhizzferDesktop"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\release"
#endif
#ifndef OutputBase
  #define OutputBase "Whizzfer-v" + MyAppVersion + "-Windows-x64-Setup"
#endif

#define MyAppName "Whizzfer"
#define MyAppPublisher "Whizzfer Project"
#define MyAppURL "https://github.com/WhizzleWhizzle/whizzfer"
#define MyAppExeName "Whizzfer.exe"

[Setup]
AppId={{F4A9C217-7B3E-4D62-9A18-2E5C8B41D609}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBase}
SetupIconFile={#SourceDir}\nsh\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=yes
CloseApplications=yes
RestartApplications=no
UsedUserAreasWarning=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "whizzfer.json,.work\*,.work"

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\nsh\icon.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\nsh\icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
