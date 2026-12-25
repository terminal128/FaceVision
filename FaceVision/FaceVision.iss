[Setup]
AppId={{1F3E2846-A0D2-40AE-A1CA-661612EEFAD4}
AppName=FaceVision
AppVersion=1.3
AppPublisher=Лев Иванаев
DefaultDirName={localappdata}\Programs\FaceVision
DefaultGroupName=FaceVision
PrivilegesRequired=lowest
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=no
DisableWelcomePage=no
WizardStyle=modern
SetupIconFile=assets\facevision.ico
UninstallDisplayIcon={app}\FaceVision.exe
OutputDir=release
OutputBaseFilename=FaceVision_Setup
Compression=lzma2/fast
SolidCompression=yes
SetupLogging=no
ChangesAssociations=no

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Ярлыки"

[Files]
Source: "dist\FaceVision\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\FaceVision"; Filename: "{app}\FaceVision.exe"
Name: "{autodesktop}\FaceVision"; Filename: "{app}\FaceVision.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\FaceVision.exe"; Description: "Запустить FaceVision"; Flags: nowait postinstall skipifsilent
