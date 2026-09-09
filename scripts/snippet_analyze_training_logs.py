import pandas as pd

df_t = pd.DataFrame(logs_tropic)
df_o = pd.DataFrame(logs_opsd)

print(f"n steps: tropic_p={len(df_t)}, opsd={len(df_o)}\n")

print("=== KL(student, old) drift per step - lower & more controlled = trust region working ===")
print("TROPIC-P  :", df_t["kl_student_old_drift"].describe().to_dict())
print("OPSD-base :", df_o["kl_student_old_drift"].describe().to_dict())
print()
print("95th percentile drift (tail behavior, where clipping vs projection differ most):")
print("TROPIC-P  :", df_t["kl_student_old_drift"].quantile(0.95))
print("OPSD-base :", df_o["kl_student_old_drift"].quantile(0.95))
print("max drift (worst single step):")
print("TROPIC-P  :", df_t["kl_student_old_drift"].max())
print("OPSD-base :", df_o["kl_student_old_drift"].max())

print("\n=== mean_s (TROPIC-P only): fraction of steps where the trust region actively engaged ===")
print("mean(s) overall     :", df_t["mean_s"].mean())
print("fraction of steps with mean_s < 1.0 (projection was NOT idle):",
      (df_t["mean_s"] < 0.999).mean())

print("\n=== training loss trajectory: mean over first vs second half (is it still improving / stable?) ===")
half = len(df_t) // 2
print("TROPIC-P  loss first half -> second half:", df_t["loss"][:half].mean(), "->", df_t["loss"][half:].mean())
print("OPSD-base loss first half -> second half:", df_o["loss"][:half].mean(), "->", df_o["loss"][half:].mean())

df_t.to_csv("logs_tropic_p.csv", index=False)
df_o.to_csv("logs_opsd.csv", index=False)
print("\nSaved logs_tropic_p.csv and logs_opsd.csv")
