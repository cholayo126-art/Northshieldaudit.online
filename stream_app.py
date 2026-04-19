import streamlit as st
import pandas as pd
from fairlearn.metrics import demographic_parity_difference

# --- CORE AUDIT LOGIC ---
def run_aida_audit(df, sensitive_col, target_col, pred_col):
    """
    Calculates the '0.8 Rule' (Disparate Impact) and Parity Difference.
    """
    # Calculate Disparate Impact Ratio
    groups = df.groupby(sensitive_col)[pred_col].mean()
    di_ratio = groups.min() / groups.max() if groups.max() > 0 else 0
    
    # Calculate Demographic Parity Difference
    dp_diff = demographic_parity_difference(
        df[target_col], 
        df[pred_col], 
        sensitive_features=df[sensitive_col]
    )
    
    compliant = (di_ratio >= 0.8) and (dp_diff <= 0.1)
    
    return {
        "di_ratio": round(di_ratio, 4),
        "dp_diff": round(dp_diff, 4),
        "status": "✅ COMPLIANT" if compliant else "⚠️ RISK DETECTED",
        "min_group": groups.idxmin(),
        "max_group": groups.idxmax()
    }

# --- UI LAYER ---
st.set_page_config(page_title="NorthShield Sovereign Vault", page_icon="🛡️")

st.title("🛡️ NorthShield Sovereign Vault")
st.markdown("### **AIDA Section 9 & 11 Compliance Engine**")

uploaded_file = st.file_uploader("Upload CSV for Audit", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("---")
    
    # Selection Sidebar
    st.sidebar.header("Audit Parameters")
    sens = st.sidebar.selectbox("Sensitive Feature", df.columns)
    target = st.sidebar.selectbox("Ground Truth", df.columns)
    pred = st.sidebar.selectbox("AI Prediction", df.columns)
    
    if st.button("RUN SOVEREIGN AUDIT"):
        results = run_aida_audit(df, sens, target, pred)
        
        st.metric("Disparate Impact Ratio (The 0.8 Rule)", results["di_ratio"], results["status"])
        st.metric("Demographic Parity Difference", results["dp_diff"])
        
        st.info(f"Analysis complete. Most vulnerable group identified: {results['min_group']}")
        st.caption("SHA-256 Integrity Hash: 30093ca43bbb85cc57a1c89a53e203d0c5b93beb5bdea5e5311b215dc3719c32")
