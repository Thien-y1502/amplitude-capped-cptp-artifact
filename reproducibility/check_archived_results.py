"""Reproducibility check for 15_J54_Amplitude_Capped_CPTP frozen data tables."""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP_SCRIPT = ROOT / "experiments" / "verify_frozen_records.py"
SUMMARY_JSON = ROOT / "experiments" / "frozen_verification_summary.json"


def main() -> None:
    subprocess.run([sys.executable, str(EXP_SCRIPT)], check=True)
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert abs(data["four_factor"]["four_factor_D"] - 0.45) < 1e-9
    assert abs(data["four_factor"]["four_factor_R"] - 0.65) < 1e-9
    assert abs(data["four_factor"]["four_factor_J_star"] - 0.90) < 1e-9
    assert data["four_factor"]["lp_64_max_abs_diff"] < 1e-14
    assert abs(data["qubit_sweep"]["U250_ratio"] - 0.498898112) < 1e-7
    assert abs(data["qubit_sweep"]["U2_bound"] - 20.540099159) < 1e-6
    assert abs(data["qubit_sweep"]["U250_bound"] - 0.164320793) < 1e-6
    print("All frozen arithmetic checks verified cleanly.")


if __name__ == "__main__":
    main()
