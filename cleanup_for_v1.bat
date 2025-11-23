@echo off
REM cleanup_for_v1.bat - Clean up repository for v1.0.0 release (Windows)

echo === Cleaning up SpeF-Phixer repository for v1.0.0 ===

REM Remove obsolete files from Git
echo Removing obsolete files...
git rm -f wrapper.py 2>nul
git rm -f bootstrap.py 2>nul
git rm -f gam_analysis.py 2>nul
git rm -f mapping.py 2>nul
git rm -f pipeline_original.py 2>nul
git rm -f pipeline_v2.py 2>nul
git rm -f scrna_patch.txt 2>nul
git rm -f patch_scrna.py 2>nul

REM Add new/updated files
echo Adding new files...
git add __init__.py
git add pipeline.py
git add README.md
git add patch_windows.py
git add setup.py
git add .gitignore
git add LICENSE
git add MANIFEST.in

REM Show status
echo.
echo === Git Status ===
git status

echo.
echo === Next Steps ===
echo 1. Review the changes above
echo 2. Commit: git commit -m "Release v1.0.0 - Clean implementation"
echo 3. Tag:    git tag -a v1.0.0 -m "Version 1.0.0"
echo 4. Push:   git push origin main --tags

pause
