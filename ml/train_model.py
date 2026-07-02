"""
ML model eğitimi — optimize_pipeline.py tarafından üretilen en iyi modeli kullanır.

Doğrudan çalıştırmak yerine önce:
  python ml/generate_training_data.py
  python ml/optimize_pipeline.py
"""

import subprocess
import sys


def main() -> None:
    print("ML eğitimi optimize_pipeline.py üzerinden yapılır.")
    subprocess.run([sys.executable, "ml/optimize_pipeline.py"], check=True)


if __name__ == "__main__":
    main()
