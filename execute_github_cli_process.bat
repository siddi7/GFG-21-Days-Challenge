@echo off
title GitHub CLI Process for GFG 21 Days Challenge

echo === GitHub CLI Manual Process for GFG 21 Days Challenge ===
echo.

REM Check if GitHub CLI is installed
where gh >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: GitHub CLI is not installed.
    echo Please install it from: https://cli.github.com/
    pause
    exit /b 1
)

echo ✓ GitHub CLI is installed
echo.

REM Check if we're in the right directory
if not exist ".git" (
    echo Error: This doesn't appear to be a git repository.
    echo Please run this script from the GFG-21-Days-Challenge directory.
    pause
    exit /b 1
)

echo ✓ Git repository found
echo.

REM Step 1: Check authentication status
echo Step 1: Checking GitHub CLI authentication status...
echo Running: gh auth status
echo.
gh auth status
echo.

REM Ask user if they want to authenticate
echo Do you need to authenticate with GitHub CLI?
echo 1. Yes - Run authentication process
echo 2. No - Continue with repository creation
echo.
choice /c 12 /m "Enter your choice"
if %errorlevel% == 1 (
    echo Running: gh auth login
    echo Follow the prompts to authenticate...
    echo.
    gh auth login
    echo.
    
    REM Check authentication again
    echo Checking authentication status after login...
    gh auth status
    echo.
)

REM Step 2: Create repository
echo Step 2: Creating repository...
echo Running: gh repo create GFG-21-Days-Challenge --public --clone=false --description "Complete portfolio of 21 cutting-edge ML/DL/GenAI projects for the GFG 21 Days Challenge" --enable-issues=true --enable-wiki=false
echo.
gh repo create GFG-21-Days-Challenge --public --clone=false --description "Complete portfolio of 21 cutting-edge ML/DL/GenAI projects for the GFG 21 Days Challenge" --enable-issues=true --enable-wiki=false
echo.

REM Step 3: Push all branches
echo Step 3: Pushing all branches...
echo Running: git push origin --all
echo.
git push origin --all
echo.

REM Step 4: Verify
echo Step 4: Verifying push...
echo Running: git branch -r
echo.
git branch -r
echo.

REM Final instructions
echo === Process Complete ===
echo.
echo Your repository should now be available at:
echo https://github.com/%USERNAME%/GFG-21-Days-Challenge
echo.
echo You can view it in your browser by running:
echo gh repo view --web
echo.
pause