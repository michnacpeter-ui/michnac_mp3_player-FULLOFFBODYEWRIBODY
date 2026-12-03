@echo off
echo === MICHNAC_PLAYER_HUDBEzdar - build EXE ===
py -m pip install -r requirements.txt pyinstaller pillow || goto :err
py make_icon.py || goto :err
py -m PyInstaller --noconfirm --onefile --windowed --name MICHNAC_PLAYER_HUDBEzdar ^
  --icon assets\icon.ico --add-data "assets;assets" ^
  --collect-all miniaudio --collect-all sounddevice --hidden-import _cffi_backend ^
  michnac_player.py || goto :err
echo.
echo HOTOVO: dist\MICHNAC_PLAYER_HUDBEzdar.exe
pause
exit /b 0
:err
echo CHYBA pri builde.
pause
