"""Day 10 - generate the synthetic placement dataset (2,000 students) exactly as in the guide."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000

df = pd.DataFrame({
    "cgpa": rng.normal(7.3, 0.9, n).clip(5, 10).round(2),
    "ssc_percent": rng.normal(75, 10, n).clip(40, 100).round(1),
    "hsc_percent": rng.normal(72, 11, n).clip(40, 100).round(1),
    "ug_percent": rng.normal(68, 9, n).clip(40, 100).round(1),
    "aptitude_score": rng.normal(62, 15, n).clip(0, 100).round(),
    "technical_score": rng.normal(58, 17, n).clip(0, 100).round(),
    "communication_score": rng.integers(1, 11, n),
    "mock_interview_score": rng.normal(60, 15, n).clip(0, 100).round(),
    "internships": rng.choice([0, 1, 2, 3], n, p=[.35, .40, .18, .07]),
    "certifications": rng.choice(range(7), n, p=[.15, .25, .25, .15, .10, .06, .04]),
    "projects": rng.choice(range(1, 6), n, p=[.20, .35, .25, .12, .08]),
    "backlogs": rng.choice(range(6), n, p=[.70, .12, .08, .05, .03, .02]),
    "extracurricular": rng.choice(["Yes", "No"], n, p=[.45, .55]),
})

score = (0.9 * (df.cgpa - 7.3)
         + 0.045 * (df.aptitude_score - 62)
         + 0.040 * (df.technical_score - 58)
         + 0.25 * (df.communication_score - 5.5)
         + 0.030 * (df.mock_interview_score - 60)
         + 0.5 * (df.internships - 1)
         + 0.15 * (df.certifications - 2)
         + 0.15 * (df.projects - 2.5)
         - 0.6 * df.backlogs
         + 0.3 * (df.extracurricular == "Yes")
         + 0.01 * (df.ssc_percent - 75))
score = score + rng.normal(0, 0.8, n)
chance = 1 / (1 + np.exp(-(score + 0.7)))
df["placed"] = np.where(rng.random(n) < chance, "Yes", "No")

for col in ["cgpa", "aptitude_score", "communication_score"]:
    df.loc[rng.random(n) < 0.02, col] = np.nan

print(df["placed"].value_counts(normalize=True))
df.to_csv("data/synthetic_placement.csv", index=False)
