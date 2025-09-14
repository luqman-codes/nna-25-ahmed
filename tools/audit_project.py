# tools/audit_project.py
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
must_dirs = ["nn_approx", "examples", "tests", "reports", "docs", "tools"]
must_files = [".gitignore", ".gitlab-ci.yml", "pytest.ini", "requirements.txt", "README.md", "docs/report.ipynb"]

print("== PROJECT AUDIT ==")
problems = []
for d in must_dirs:
    if not (ROOT / d).exists():
        problems.append(f"Missing directory: {d}")
for f in must_files:
    if not (ROOT / f).exists():
        problems.append(f"Missing file: {f}")

if problems:
    print("\n".join(problems))
    sys.exit(1)
else:
    print("All required files/folders present ✅")
