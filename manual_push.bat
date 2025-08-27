@echo off
title GFG 21 Days Challenge Manual Push

echo === GFG 21 Days Challenge Manual Push Script ===
echo.

REM Check if we're in the right directory
if not exist ".git" (
    echo Error: This doesn't appear to be a git repository.
    echo Please run this script from the GFG-21-Days-Challenge directory.
    pause
    exit /b 1
)

echo Current directory: %cd%
echo.

REM Check git status
echo Checking git status...
git status --porcelain
echo.

REM Add all files if needed
echo Adding all files to git...
git add .
echo.

REM Commit if needed
echo Creating final commit...
git commit -m "Finalize all 21 projects for GFG 21 Days Challenge"
echo.

REM Set remote origin
echo Setting remote origin...
git remote remove origin >nul 2>&1
git remote add origin https://github.com/siddi7/GFG-21-Days-Challenge.git
echo.

REM Show remote
echo Remote configuration:
git remote -v
echo.

REM Instructions for manual push
echo === Manual Push Instructions ===
echo.
echo 1. First, create the repository on GitHub:
echo    - Go to https://github.com/new
echo    - Repository name: GFG-21-Days-Challenge
echo    - Public
echo    - Leave all checkboxes unchecked
echo    - Click "Create repository"
echo.
echo 2. After creating the repository, run these commands:
echo    git push -u origin GFG-21-Days-Challenge
echo    git push origin --all
echo.
echo 3. When prompted for authentication:
echo    - Enter your GitHub username
echo    - Enter your GitHub password or personal access token
echo.
echo 4. Visit your repository at: https://github.com/siddi7/GFG-21-Days-Challenge
echo    to verify that all branches have been pushed successfully.
echo.
pause