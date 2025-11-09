import os
import shutil
import json
import subprocess
from git import Repo
from pathlib import Path
from tqdm import tqdm

# ---------- Configuration ----------
REPO_URL = "https://github.com/crytic/not-so-smart-contracts.git"
LOCAL_REPO = "not-so-smart-contracts"
DATASET_DIR = Path("dataset")
CONTRACTS_DIR = DATASET_DIR / "contracts"
LABELS_DIR = DATASET_DIR / "labels"
REPORTS_DIR = DATASET_DIR / "reports"

# ---------- Step 1: Clone repo ----------
if not os.path.exists(LOCAL_REPO):
    print("📥 Cloning Not-So-Smart-Contracts repo...")
    Repo.clone_from(REPO_URL, LOCAL_REPO)
else:
    print("✅ Repo already cloned. Skipping.")

# ---------- Step 2: Walk through and auto-label ----------
for root, dirs, files in os.walk(LOCAL_REPO):
    for f in files:
        if f.endswith(".sol"):
            full_path = os.path.join(root, f)
            rel = os.path.relpath(root, LOCAL_REPO)
            category = rel.split(os.sep)[0]  # e.g. reentrancy
            if category.lower().startswith(".git"):
                continue

            # Create output paths
            dst_contract = CONTRACTS_DIR / category / f
            dst_label = LABELS_DIR / category / f.replace(".sol", ".json")
            dst_report = REPORTS_DIR / category / f.replace(".sol", ".json")

            # Ensure dirs
            dst_contract.parent.mkdir(parents=True, exist_ok=True)
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            dst_report.parent.mkdir(parents=True, exist_ok=True)

            # Copy contract file
            shutil.copy2(full_path, dst_contract)

            # ---------- Step 3: Generate Slither report ----------
            try:
                subprocess.run(
                    ["slither", str(dst_contract), "--json", str(dst_report)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=60
                )
            except subprocess.TimeoutExpired:
                print(f"⏱️ Timeout on {f}")
                continue
            except Exception as e:
                print(f"❌ Slither failed on {f}: {e}")
                continue

            # ---------- Step 4: Create label JSON ----------
            label_data = {
                "file": str(dst_contract),
                "vulnerability_type": category,
                "source": "NotSoSmartContracts",
                "slither_report_path": str(dst_report)
            }

            with open(dst_label, "w", encoding="utf-8") as w:
                json.dump(label_data, w, indent=2)

print("\n🎉 Dataset preparation complete!")
print(f"Contracts: {CONTRACTS_DIR}")
print(f"Labels: {LABELS_DIR}")
print(f"Reports: {REPORTS_DIR}")
