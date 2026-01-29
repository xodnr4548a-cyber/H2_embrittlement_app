import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# =========================================================
# 0) 기본 설정
# =========================================================
st.set_page_config(page_title="Hydrogen Embrittlement Predictor", layout="centered")

MODEL_FILE = "gpr_delta_nts_model.pkl"
SCALER_FILE = "scaler.pkl"

st.title("Hydrogen Embrittlement Predictor")
st.write("투과도 실험 결과 기반 ΔNTS 예측 + 신뢰구간(불확실성) 표시")
st.caption("D_eff, J_perm은 입력 편의를 위해 스케일(×10^12 등)로 입력받고 내부에서 원래 단위로 변환합니다.")

# =========================================================
# 1) 파일 확인
# =========================================================
missing = []
if not os.path.exists(MODEL_FILE):
    missing.append(MODEL_FILE)
if not os.path.exists(SCALER_FILE):
    missing.append(SCALER_FILE)

if missing:
    st.error("필수 파일을 찾을 수 없습니다. app.py와 같은 폴더에 아래 파일을 두세요:")
    for m in missing:
        st.write(f"- {m}")
    st.stop()

# =========================================================
# 2) 로드
# =========================================================
model = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)

# =========================================================
# 3) feature 이름 확보
# =========================================================
if hasattr(scaler, "feature_names_in_"):
    expected_features = list(scaler.feature_names_in_)
else:
    expected_features = ["D_eff", "J_perm", "current_A_m2", "charging_flag"]

st.info(f"모델 입력 변수(학습 기준): {expected_features}")

# =========================================================
# 4) 입력 UI
# =========================================================
st.subheader("Input")

scale_power = st.selectbox("D, J 입력 스케일", ["×10^12 (추천)", "×10^13", "원래 단위 그대로"], index=0)
if scale_power == "×10^12 (추천)":
    SCALE = 1e-12
    label_suffix = " (입력값 × 1e-12 로 변환)"
elif scale_power == "×10^13":
    SCALE = 1e-13
    label_suffix = " (입력값 × 1e-13 로 변환)"
else:
    SCALE = 1.0
    label_suffix = " (원래 단위 입력)"

D_eff_scaled = st.number_input(f"D_eff{label_suffix}", value=4.940, step=0.001, format="%.6f")
J_perm_scaled = st.number_input(f"J_perm{label_suffix}", value=8.840, step=0.001, format="%.6f")

D_eff = D_eff_scaled * SCALE
J_perm = J_perm_scaled * SCALE

current_A_m2 = st.number_input("current_A_m2 (A/m²)", value=0.5, step=0.1, format="%.3f")
charging = st.selectbox("Charging Condition", ["non (0)", "in_situ (1)"])
charging_flag = 0 if charging.startswith("non") else 1

st.caption(f"변환된 값: D_eff={D_eff:.6e}, J_perm={J_perm:.6e}")

# (선택) 실측 ΔNTS를 입력하면 오차/σ까지 보여줌
st.subheader("Optional: Ground Truth")
use_truth = st.checkbox("실측 ΔNTS(변화량)도 입력해서 오차를 같이 보기", value=False)
y_true = None
if use_truth:
    y_true = st.number_input("실측 ΔNTS", value=-157.0, step=1.0, format="%.3f")

# =========================================================
# 5) 예측 (평균 + 표준편차 + 신뢰구간)
# =========================================================
if st.button("Predict (Mean + Interval)"):
    input_dict = {
        "D_eff": D_eff,
        "J_perm": J_perm,
        "current_A_m2": current_A_m2,
        "charging_flag": charging_flag,
    }

    X_new = pd.DataFrame([{f: input_dict.get(f, None) for f in expected_features}])

    if X_new.isna().any(axis=None):
        st.error("입력값이 부족합니다. 누락된 컬럼이 있습니다. (모델 feature와 앱 입력을 맞춰야 합니다)")
        st.write(X_new.isna().sum())
        st.stop()

    X_scaled = scaler.transform(X_new)

    # GPR: 평균 + 표준편차
    mu_arr, std_arr = model.predict(X_scaled, return_std=True)
    mu = float(mu_arr[0])
    std = float(std_arr[0])

    # 신뢰구간
    ci68 = (mu - 1.0 * std, mu + 1.0 * std)
    ci95 = (mu - 1.96 * std, mu + 1.96 * std)

    st.success(f"Predicted ΔNTS (mean): {mu:.3f}")
    st.write(f"Uncertainty (σ): {std:.3f}")
    st.write(f"68% interval (±1σ): [{ci68[0]:.3f}, {ci68[1]:.3f}]")
    st.write(f"95% interval (±1.96σ): [{ci95[0]:.3f}, {ci95[1]:.3f}]")

    # 실측과 비교 (선택)
    if use_truth and y_true is not None:
        err = float(y_true - mu)
        z = abs(err) / (std + 1e-12)

        st.subheader("Error Check")
        st.write(f"실측 ΔNTS: {y_true:.3f}")
        st.write(f"오차 (실측-예측): {err:.3f}")
        st.write(f"|오차| / σ = {z:.2f}")

        inside68 = (y_true >= ci68[0]) and (y_true <= ci68[1])
        inside95 = (y_true >= ci95[0]) and (y_true <= ci95[1])

        if inside95:
            st.info("✅ 실측값이 95% 예측구간 안에 있습니다. (모델 불확실성 관점에서 '납득 가능한' 오차)")
        elif inside68:
            st.warning("⚠️ 실측값이 68% 구간 안이지만 95% 구간 밖입니다. (불확실성이 다소 과소/특이점 가능)")
        else:
            st.error("❌ 실측값이 95% 예측구간 밖입니다. (새 강종/새 메커니즘 또는 변수 부족 가능)")

    with st.expander("입력값(모델 투입 직전) 확인"):
        st.write(X_new)
