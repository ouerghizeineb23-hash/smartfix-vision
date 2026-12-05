@echo off
REM SmartFix Vision - double-click to start the demo app.
REM Runs from the project folder (so the theme loads), checks the environment,
REM retrains the models only if they are missing, then opens the app in the browser.

cd /d "%~dp0"
title SmartFix Vision
echo.
echo   =============================================
echo     SmartFix Vision - demarrage de l'application
echo   =============================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement Python introuvable : .venv
    echo          Installez-le avec : python -m venv .venv
    echo          puis : .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "data\mvtec\bottle\test" (
    echo [ERREUR] Jeu de donnees introuvable : data\mvtec\bottle
    echo          Extrayez bottle.tar.xz dans data\mvtec
    pause
    exit /b 1
)

if not exist "models\bottle_stat.npz" (
    echo Modele A absent : entrainement en cours...
    ".venv\Scripts\python.exe" scripts\train_stat.py || goto :fail
)
if not exist "models\bottle_deep.pt" (
    echo Modele B absent : entrainement en cours ^(1 a 2 minutes^)...
    ".venv\Scripts\python.exe" scripts\train_deep.py || goto :fail
)

echo Ouverture de l'application dans le navigateur...
echo Pour arreter : fermez cette fenetre ou appuyez sur Ctrl+C.
echo.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
goto :eof

:fail
echo [ERREUR] L'entrainement a echoue. Voir le message ci-dessus.
pause
exit /b 1
