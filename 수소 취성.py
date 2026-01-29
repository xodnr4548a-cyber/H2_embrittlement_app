
# ===============================
# 1. 라이브러리
# ===============================
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score
import joblib


# ===============================
# 2. 엑셀 데이터 불러오기
# ===============================
file_path = "hydrogen_embrittlement_raw.xlsx.xlsx"
df = pd.read_excel(file_path)

print("원본 데이터 확인")
print(df.head())


# ===============================
# 3. charging 조건 수치화
# ===============================
df["charging_flag"] = df["charging"].map({
    "non": 0,
    "in_situ": 1
})


# ===============================
# 4. non-charging 기준 NTS (강종별)
# ===============================
non_mean = (
    df[df["charging_flag"] == 0]
    .groupby("steel_id")["NTS"]
    .mean()
)

df["NTS_non_mean"] = df["steel_id"].map(non_mean)


# ===============================
# 5. ΔNTS 정의 (⭐ 핵심)
# ===============================
df["delta_NTS"] = df["NTS"] - df["NTS_non_mean"]

print("\nΔNTS 확인")
print(df[["steel_id", "charging", "NTS", "delta_NTS"]].head())


# ===============================
# 6. 모델 입력 / 출력 정의
# ===============================
features = [
    "D_eff",
    "J_perm",
    "current_A_m2",
    "charging_flag"
]

target = "delta_NTS"

df_model = df[features + [target]].dropna()

X = df_model[features]
y = df_model[target]

print("\n모델 입력 shape:", X.shape)
print("모델 출력 shape:", y.shape)


# ===============================
# 7. 스케일링
# ===============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ===============================
# 8. GPR 모델 정의 및 학습
# ===============================
kernel = (
    RBF(length_scale=np.ones(X.shape[1])) +
    WhiteKernel(noise_level=1e-6)
)

model = GaussianProcessRegressor(
    kernel=kernel,
    normalize_y=True,
    n_restarts_optimizer=10,
    random_state=42
)

model.fit(X_scaled, y)

print("\n모델 학습 완료")
print("최적 커널:", model.kernel_)

# ===============================
# 8-1. 학습 데이터 예측 및 R²
# ===============================
y_pred = model.predict(X_scaled)

r2 = r2_score(y, y_pred)

print("\n[모델 성능]")
print("R² score:", r2)

# ===============================
# 9. 새 실험 조건 ΔNTS 예측
# ===============================
new_exp = pd.DataFrame({
    "D_eff": [4.94E-12


],
    "J_perm": [1.86E-11


],
    "current_A_m2": [0.5],
    "charging_flag": [1]
})

new_exp_scaled = scaler.transform(new_exp)

pred_delta_nts, pred_std = model.predict(
    new_exp_scaled,
    return_std=True
)

print("\n[예측 결과]")
print("ΔNTS:", pred_delta_nts[0])
print("불확실성 (σ):", pred_std[0])


# ===============================
# 10. RNTS로 환산 (선택)
# ===============================
# 기준 NTS 하나 정해서 환산
NTS_ref = df["NTS_non_mean"].mean()

pred_rnts = 1.0 + pred_delta_nts / NTS_ref

print("환산 RNTS:", pred_rnts[0])


# ===============================
# 11. 모델 저장
# ===============================
joblib.dump(model, "gpr_delta_nts_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n모델 및 스케일러 저장 완료")



import joblib

# 모델 저장
joblib.dump(model, "gpr_rnts_model.pkl")

# 스케일러 저장
joblib.dump(scaler, "scaler.pkl")

print("모델과 스케일러 저장 완료")
