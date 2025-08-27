#!/usr/bin/env python3
"""
Final verification script for GFG 21 Days Challenge GitHub push
"""

import os
import subprocess
import sys

def run_command(command):
    """Run a shell command and return the output"""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return result.returncode, result.stdout, result.stderr
    except Exception as e:
        return -1, "", str(e)

def check_git_status():
    """Check if git repository is clean"""
    code, stdout, stderr = run_command("git status --porcelain")
    if code != 0:
        print(f"Error checking git status: {stderr}")
        return False
    
    if stdout.strip():
        print("Warning: Uncommitted changes found!")
        print(stdout)
        return False
    
    print("✓ Git repository is clean")
    return True

def check_branches():
    """Check if all required branches exist"""
    code, stdout, stderr = run_command("git branch --list")
    if code != 0:
        print(f"Error checking branches: {stderr}")
        return False
    
    branches = [line.strip().replace("* ", "") for line in stdout.split("\n") if line.strip()]
    
    required_branches = [
        "GFG-21-Days-Challenge",
        "project-01-titanic-survival-prediction",
        "project-02-digit-recognizer",
        "project-03-real-time-object-detection",
        "project-04-image-classification-transfer",
        "project-05-neural-style-transfer",
        "project-06-time-series-deep-learning",
        "project-07-hugging-face-pipelines",
        "project-08-custom-text-generation",
        "project-09-nl-to-sql",
        "project-10-smart-ocr-bot",
        "project-11-intelligent-search-engine",
        "project-12-ai-browser-agent",
        "project-13-rag-knowledge-chatbot",
        "project-14-ai-research-agents",
        "project-15-autonomous-market-analyst",
        "project-16-ai-newsletter-pipeline",
        "project-17-netflix-content-strategy",
        "project-18-energy-demand-forecasting",
        "project-19-custom-text-generation-engine",
        "project-20-rag-knowledge-base-chatbot",
        "project-21-ai-browser-agent-web"
    ]
    
    missing_branches = [branch for branch in required_branches if branch not in branches]
    
    if missing_branches:
        print(f"Missing branches: {missing_branches}")
        return False
    
    print(f"✓ All {len(required_branches)} branches are present")
    return True

def check_remote():
    """Check if remote is properly configured"""
    code, stdout, stderr = run_command("git remote -v")
    if code != 0:
        print(f"Error checking remote: {stderr}")
        return False
    
    if "github.com/siddi7/GFG-21-Days-Challenge" in stdout:
        print("✓ Remote is properly configured for your GitHub account")
        return True
    else:
        print("✗ Remote is not configured for your GitHub account")
        print("Please run: git remote set-url origin https://github.com/siddi7/GFG-21-Days-Challenge.git")
        return False

def push_all_branches():
    """Push all branches to GitHub"""
    print("Pushing all branches to GitHub...")
    code, stdout, stderr = run_command("git push origin --all")
    
    if code == 0:
        print("✓ Successfully pushed all branches to GitHub!")
        return True
    else:
        print(f"✗ Error pushing to GitHub: {stderr}")
        return False

def main():
    """Main verification function"""
    print("=== GFG 21 Days Challenge - Final Push Verification ===")
    print()
    
    # Check if we're in the right directory
    if not os.path.exists(".git"):
        print("Error: This doesn't appear to be a git repository.")
        print("Please run this script from the GFG-21-Days-Challenge directory.")
        return False
    
    # Run all checks
    checks = [
        ("Git Status", check_git_status),
        ("Branches", check_branches),
        ("Remote Configuration", check_remote)
    ]
    
    all_passed = True
    for check_name, check_func in checks:
        print(f"Checking {check_name}...")
        if not check_func():
            all_passed = False
        print()
    
    if all_passed:
        print("🎉 All checks passed! Ready to push to GitHub.")
        print()
        print("IMPORTANT: Make sure you've created the repository on GitHub first:")
        print("1. Go to https://github.com/new")
        print("2. Repository name: GFG-21-Days-Challenge")
        print("3. Public")
        print("4. Leave all checkboxes unchecked")
        print("5. Click 'Create repository'")
        print()
        response = input("Have you created the repository on GitHub? (y/N): ")
        if response.lower() == 'y':
            if push_all_branches():
                print()
                print("================================================================")
                print("🎉 SUCCESS! All projects have been pushed to GitHub!")
                print("Visit: https://github.com/siddi7/GFG-21-Days-Challenge")
                print("================================================================")
                return True
            else:
                print()
                print("Please follow the manual instructions in GITHUB_PUSH_INSTRUCTIONS.md")
        else:
            print()
            print("Please create the repository first, then run this script again.")
    else:
        print("❌ Some checks failed. Please fix the issues above.")
        print("Refer to GITHUB_PUSH_INSTRUCTIONS.md for detailed help.")
    
    return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)