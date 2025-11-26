@echo off
REM cleanup_for_v1.bat - Clean up repository for v1.0.0 release (Windows)
REM Based on actual directory structure of spef-phixer-jupyter

echo ======================================================
echo   Cleaning up SpeF-Phixer repository for v1.0.0
echo ======================================================
echo.

REM ===== Remove obsolete files =====
echo [1/4] Removing obsolete files...
git rm -f wrapper.py 2>nul
git rm -f bootstrap.py 2>nul
git rm -f gam_analysis.py 2>nul
git rm -f mapping.py 2>nul
git rm -f overlay.py 2>nul
git rm -f pipeline_original.py 2>nul
git rm -f pipeline_v2.py 2>nul
git rm -f scrna_patch.txt 2>nul
git rm -f patch_scrna.py 2>nul
git rm -f patch_windows.py 2>nul

REM Remove old files from spef_phixer/ if they exist
git rm -f spef_phixer/overlay.py 2>nul
git rm -f spef_phixer/bootstrap.py 2>nul
git rm -f spef_phixer/mapping.py 2>nul
git rm -f spef_phixer/gam_analysis.py 2>nul

echo    Done.
echo.

REM ===== Add core package files =====
echo [2/4] Adding core package files...
git add README.md
git add LICENSE
git add requirements.txt
git add .gitignore

REM Package source files
git add spef_phixer/__init__.py
git add spef_phixer/pipeline.py
git add spef_phixer/scrna.py

echo    Done.
echo.

REM ===== Add config and documentation =====
echo [3/4] Adding configuration and documentation...
git add config/config_example.yaml

REM Notebooks (optional, but recommended for users)
git add notebooks/spef_phixer_demo.ipynb

echo    Done.
echo.

REM ===== Add example data =====
echo [4/4] Adding example data...
git add data/example_patch/annotation.csv
git add data/example_patch/patch_001.jpg
git add data/example_patch/ai_label_profiles/cells_expression_with_classification.csv
git add data/example_patch/ai_label_profiles/cell_counts_per_label.csv
git add data/example_patch/ai_label_profiles/mean_expression_profiles.csv
git add data/example_patch/ai_label_profiles/std_expression_profiles.csv

echo    Done.
echo.

REM ===== Show status =====
echo ======================================================
echo   Git Status
echo ======================================================
git status

echo.
echo ======================================================
echo   Files to be committed (staged changes)
echo ======================================================
git diff --cached --name-status

echo.
echo ======================================================
echo   Next Steps
echo ======================================================
echo 1. Review the changes above carefully
echo 2. Test the package:
echo      pip install -e .
echo      python -m spef_phixer.pipeline config/config_example.yaml
echo.
echo 3. If everything works, commit:
echo      git commit -m "Release v1.0.0 - Production ready"
echo.
echo 4. Create release tag:
echo      git tag -a v1.0.0 -m "Version 1.0.0 - Initial public release"
echo.
echo 5. Push to GitHub:
echo      git push origin main
echo      git push origin v1.0.0
echo.
echo ======================================================

pause