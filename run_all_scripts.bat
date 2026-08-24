@echo off

if not defined HF_TOKEN (
    echo ERROR: HF_TOKEN environment variable must be set.
    exit /b 1
)

where uv >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=uv run python
    goto found
)

where python >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=python
    goto found
)

where py >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=py
    goto found
)

echo ERROR: Python execution command was not found.
exit /b 1

:found

echo Running: %PYTHON_CMD% download_bibles.py
%PYTHON_CMD% download_bibles.py || exit /b 1

echo Running: %PYTHON_CMD% count_characters_and_tokens.py --dataset=bible
%PYTHON_CMD% count_characters_and_tokens.py --dataset=bible || exit /b 1

echo Running: %PYTHON_CMD% count_characters_and_tokens.py --dataset=flores_plus
%PYTHON_CMD% count_characters_and_tokens.py --dataset=flores_plus || exit /b 1

echo Running: %PYTHON_CMD% analyze_tokenizer_vocabularies.py
%PYTHON_CMD% analyze_tokenizer_vocabularies.py || exit /b 1

echo Running: %PYTHON_CMD% generate_visualizations.py
%PYTHON_CMD% generate_visualizations.py || exit /b 1
