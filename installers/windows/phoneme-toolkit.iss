#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{B48C8D4A-8D6E-498E-B5A4-2F2A56B45B82}
AppName=Phoneme Toolkit
AppVersion={#MyAppVersion}
AppPublisher=rsyue
AppPublisherURL=https://github.com/rsyue/phoneme-toolkit
DefaultDirName={localappdata}\PhonemeToolkit
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\..\dist\installers
OutputBaseFilename=phoneme-toolkit-{#MyAppVersion}-windows-setup
SetupIconFile=..\..\src\phoneme_toolkit\static\favicon.ico
WizardImageFile=build\wizard-banner.bmp
WizardSmallImageFile=build\wizard-small.bmp
WizardStyle=modern
Compression=lzma2
SolidCompression=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"; Flags: checkedonce

[Files]
Source: "launch.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup_env.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\src\phoneme_toolkit\static\favicon.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\docs\images\logo.png"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autodesktop}\Phoneme Toolkit"; Filename: "powershell.exe"; Parameters: "-NoExit -ExecutionPolicy Bypass -File ""{app}\launch.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\favicon.ico"; Tasks: desktopicon
Name: "{autoprograms}\Phoneme Toolkit"; Filename: "powershell.exe"; Parameters: "-NoExit -ExecutionPolicy Bypass -File ""{app}\launch.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\favicon.ico"

[Run]
Filename: "powershell.exe"; Parameters: "-NoExit -ExecutionPolicy Bypass -File ""{app}\launch.ps1"""; Description: "Launch Phoneme Toolkit"; Flags: nowait postinstall skipifsilent; Check: IsSetupSucceeded

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"

[Code]
var
  SetupSucceeded: Boolean;
  SetupExitCode: Integer;

function IsSetupSucceeded(): Boolean;
begin
  Result := SetupSucceeded;
end;

function GetCustomSetupExitCode(): Integer;
begin
  Result := SetupExitCode;
end;

function FindUvExecutable(): String;
var
  Candidate: String;
  ResultCode: Integer;
begin
  Result := '';
  if Exec('where.exe', 'uv', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0) then
  begin
    Result := 'uv';
    Exit;
  end;

  Candidate := ExpandConstant('{%USERPROFILE}\.local\bin\uv.exe');
  if FileExists(Candidate) then
  begin
    Result := Candidate;
    Exit;
  end;

  Candidate := ExpandConstant('{%USERPROFILE}\.cargo\bin\uv.exe');
  if FileExists(Candidate) then
  begin
    Result := Candidate;
    Exit;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Result := '';
  if FindUvExecutable() <> '' then
    Exit;

  if MsgBox(
    'uv is not installed yet.' + #13#10 + #13#10 +
    'Install uv now from https://astral.sh/uv/install.ps1 so Phoneme Toolkit can create its Python environment?',
    mbConfirmation,
    MB_YESNO
  ) <> IDYES then
  begin
    Result := 'Installation cancelled because uv is required.';
    Exit;
  end;

  if not Exec(
    'powershell.exe',
    '-NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"',
    '',
    SW_SHOW,
    ewWaitUntilTerminated,
    ResultCode
  ) or (ResultCode <> 0) then
  begin
    Result := 'Failed to install uv automatically. Install it manually from https://astral.sh/uv/install.ps1 and re-run setup.';
    Exit;
  end;

  if FindUvExecutable() = '' then
    Result := 'uv was installed but could not be found on PATH. Restart Windows or add uv to PATH and re-run setup.';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  PowerShellExe: String;
  ErrMsg: String;
begin
  if CurStep <> ssPostInstall then
    Exit;

  SetupSucceeded := False;
  SetupExitCode := 1;
  ResultCode := -1;
  PowerShellExe := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
  if not Exec(
    PowerShellExe,
    ExpandConstant('-NoProfile -ExecutionPolicy Bypass -File "{app}\setup_env.ps1" -InstallDir "{app}"'),
    '',
    SW_SHOW,
    ewWaitUntilTerminated,
    ResultCode
  ) then
  begin
    ErrMsg := 'Failed to start PowerShell to set up the Python environment: ' + SysErrorMessage(ResultCode);
    Log(ErrMsg);
    SuppressibleMsgBox(ErrMsg, mbError, MB_OK, IDOK);
    Exit;
  end;

  if ResultCode <> 0 then
  begin
    SetupExitCode := ResultCode;
    ErrMsg :=
      'Failed to create the Phoneme Toolkit Python environment (exit code ' + IntToStr(ResultCode) + ').' + #13#10 + #13#10 +
      'Verify your internet connection and that uv is working, then re-run this installer.';
    Log(ErrMsg);
    SuppressibleMsgBox(ErrMsg, mbError, MB_OK, IDOK);
    Exit;
  end;

  SetupSucceeded := True;
  SetupExitCode := 0;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and (not SetupSucceeded) then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'Phoneme Toolkit Setup Incomplete';
    WizardForm.FinishedLabel.Caption :=
      'Files were copied, but creating the Python environment failed. Check your connection and uv installation, then re-run this installer.';
  end;
end;
